"""`python -m qwartz.hub install`: one Hugging Face repo into the models folder with `hf download`
(docs/PROTOCOL.md, Hub helper, install).

The repo is classified first, from its tree and config.json, so only what Qwartz can run is fetched. The files go to
`<models>/.installing-<name>`, which the folder scans skip, and the folder becomes `<models>/<name>` only once every
planned file is there at its tree size. The record (`.qwartz-install.json`) is written before `hf` starts, so a
paused or failed attempt can be resumed from it. An exclusive `flock` on `.qwartz-install.lock`, taken by the helper
and inherited by `hf`, tells a running attempt from a dead one; the record's pid never does, since pids are reused.

SIGTERM or SIGINT to the helper, and EOF on a stdin that is a pipe or a socket (the app quit or died), pause the
install: `hf` is stopped, the `.incomplete` files it leaves are deleted, the finished files stay, and `paused` is
sent. `hf` skips the finished files, so Resume fetches only what is missing; a file that was still downloading starts
over, since huggingface_hub never resumes a partial file (RECON §17).

Progress follows `hf`'s transfer bar, the bytes received from the network, which moves several times a second; the
bytes on disk and the reconstruction bar move only when xet flushes, tens of seconds apart (RECON §17).
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import select
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import unicodedata
from collections import deque
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import IO

from qwartz import registry
from qwartz.catalog import INSTALL_RECORD, REASON_CANT_TELL, Classification, RepoFile, read_install_record
from qwartz.hub import (
    ALREADY_INSTALLED,
    BAD_REQUEST,
    COMMIT,
    DISK_FULL,
    DOWNLOAD_FAILED,
    GATED,
    INSTALL_LOCK,
    INTERNAL,
    NOT_FOUND,
    STAGING_PREFIX,
    UNSUPPORTED,
    Emit,
    Emitter,
    HubBackend,
    HubError,
    command_text,
    folder_name_for,
    hf_command_line,
    is_repo_id,
    resolve_commit,
    resolve_files,
    scrub,
)

log = logging.getLogger("qwartz.hub.install")

HF_COMMAND_ENV = "QWARTZ_HF_COMMAND"  # a JSON list that replaces `<python> -m huggingface_hub.cli.hf` (tests)
AGENT_VARIABLES = ("AI_AGENT", "AGENT", "CLAUDECODE", "CLAUDE_CODE")  # hf's agent detection (RECON §17)
PROGRESS_SETTINGS = {  # byte progress bars on a pipe, and no update check
    "TQDM_POSITION": "-1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "0",
    "HF_HUB_DISABLE_UPDATE_CHECK": "1",
}
DISK_MARGIN_BYTES = 2 * 1024**3  # free space left after an install
PROGRESS_SECONDS = 0.25  # at most one progress event this often
HEARTBEAT_SECONDS = 1.0  # a progress event this often even without new bytes, so the rate can fall
RATE_WINDOW_SECONDS = 5.0  # bytes_per_s is the rate over this window
POLL_SECONDS = 0.1
HF_STOP_SECONDS = 3.0  # SIGTERM to hf, then SIGKILL
LOCK_RETRY_SECONDS = 0.2  # a held lock: try again this long before reading its pid (a scan probe is an instant)
PID_WAIT_SECONDS = 1.0  # a held lock whose file shows no pid yet: its holder has only just taken it
STOP_TERM_SECONDS = 3.0  # stopping a live attempt: SIGTERM, then SIGKILL after this
STOP_KILL_SECONDS = 2.0  # and then wait this long more
SIGNAL_EXIT_GRACE_SECONDS = 1.0  # hf died of a signal: wait this long for the helper's own SIGTERM to arrive
# Top-level names in the staging folder that a repo holding one can't be installed over, compared folded (`_folded`),
# as macOS's volumes compare them: Qwartz's own (the record, its temporary copy and the install lock all start with
# RESERVED_PREFIX) and hf's folder.
RESERVED_PREFIX = ".qwartz-"
RESERVED_FOLDER = ".cache"  # hf's metadata and .incomplete files
# hf's lines for a repo, revision or file the Hub doesn't have (huggingface_hub cli/_errors.py:39-105): the label is
# "Repository", or the repo type capitalized. Not "Local entry not found. <cause>", which hf prints when a file's
# check fails from a connection error, a timeout or a Hub 5xx (file_download.py:1959-1965): that is download_failed.
HF_NOT_FOUND = re.compile(
    r"(?:Repository|Model|Dataset|Space)(?: '[^']*')? not found\."
    r"|(?:Revision|File) not found in "
)

_STDIN = object()  # install()'s default: the process's own stdin


def install(
    backend: HubBackend,
    repo: str,
    sha: str,
    models_dir: Path,
    name: str | None = None,
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
    emit: Emit | None = None,
    hf_command: list[str] | None = None,
    stdin: IO | object | None = _STDIN,
) -> int:
    """Install `repo` at commit `sha` into `models_dir` (PROTOCOL, install), sending `plan`, `progress`, and then
    `installed`, `paused` or `error` through `emit` (default: JSON lines on stdout). Returns the exit status: 0 when
    installed or paused, 1 after an `error`.

    `hf_command` replaces `QWARTZ_HF_COMMAND`, which replaces `<python> -m huggingface_hub.cli.hf`. `stdin` is
    watched for EOF when it is a pipe or a socket (default: sys.stdin; None: not watched). A SIGTERM or SIGINT
    handler is installed for the run when this is the main thread, and the previous one put back after."""
    run = _Install(
        backend=backend,
        repo=repo,
        sha=sha,
        models_dir=Path(models_dir).expanduser().absolute(),  # hf runs in "/", so its --local-dir is absolute
        name=name,
        include=tuple(include),
        exclude=tuple(exclude),
        emit=emit if emit is not None else Emitter(sys.stdout),
        hf_command=list(hf_command) if hf_command is not None else None,
        stdin=sys.stdin if stdin is _STDIN else stdin,
    )
    return run.run()


class _Install:
    def __init__(self, *, backend, repo, sha, models_dir, name, include, exclude, emit, hf_command, stdin):
        self.backend: HubBackend = backend
        self.repo: str = repo
        self.sha: str = sha
        self.models_dir: Path = models_dir
        self.name: str | None = name
        self.include: tuple[str, ...] = include
        self.exclude: tuple[str, ...] = exclude
        self.emit: Emit = emit
        self.hf_command = hf_command
        self.stdin = stdin
        # Set by a signal handler or the stdin thread, so a plain attribute: a handler must not take a lock.
        self.stop_reason: str | None = None
        self.finished = False
        self.lock_fd: int | None = None
        self.hf: subprocess.Popen | None = None
        self.hf_output: _HfOutput | None = None
        self.readers: list[threading.Thread] = []
        self.watcher: threading.Thread | None = None
        self.previous_handlers: dict[int, object] = {}

    def run(self) -> int:
        self._catch_signals()
        self._watch_stdin()
        try:
            return self._install()
        except HubError as e:
            log.info("install: %s", e.code)
            self.emit("error", code=e.code, message=scrub(e.message))
            return 1
        finally:
            self.finished = True
            self._stop_hf()
            self._close_readers()
            if self.lock_fd is not None:
                if self.hf is None or self.hf.poll() is not None:
                    _empty_lock(self.lock_fd)  # no stale pid is left behind to be signalled
                os.close(self.lock_fd)  # releases the install lock
                self.lock_fd = None
            self._restore_signals()
            if self.watcher is not None:
                self.watcher.join(1.0)

    # The steps --------------------------------------------------------------------------------------------------

    def _install(self) -> int:
        _check_arguments(self.repo, self.sha, self.name, self.include, self.exclude)
        commit = resolve_commit(self.backend, self.repo, self.sha)
        if commit.sha != self.sha:
            raise HubError(INTERNAL, f"Hugging Face resolved {self.sha} to another commit of {self.repo}.")
        repo = commit.repo
        # The id asked for still names this repo's folders when the Hub redirected it (a renamed repo): a resume
        # with the record's old id resumes, and the record takes the new one.
        asked = (self.repo,)
        name = folder_name_for(repo, self.models_dir, self.sha, self.name, also=asked)
        final = self.models_dir / name
        staging = self.models_dir / f"{STAGING_PREFIX}{name}"
        # A resume fetches what the paused install planned: a call without patterns takes the record's.
        paused = _paused_patterns(staging, (repo, *asked), self.sha) if os.path.lexists(staging) else None
        if paused is not None and not self.include and not self.exclude:
            self.include, self.exclude = paused
        # 1. What it is, from the tree and config.json.
        resolved = resolve_files(self.backend, commit, self.include, self.exclude)
        classification = resolved.classification
        _check_installable(repo, classification, resolved.files)
        planned = {f.path: f.size for f in resolved.files}
        total = sum(planned.values())
        # 2. Not over a folder that is already there.
        if os.path.lexists(final):
            raise HubError(ALREADY_INSTALLED, f"{name} is already in the models folder.")
        if os.path.lexists(staging):
            # 3. A paused install of the same repo, commit and patterns: stop any attempt still running, then
            # resume it.
            if paused is None:
                raise HubError(BAD_REQUEST, _paused_elsewhere(staging))
            if (set(self.include), set(self.exclude)) != (set(paused[0]), set(paused[1])):
                raise HubError(
                    BAD_REQUEST,
                    f"The install paused in {staging.name} was started with other --include or --exclude "
                    "patterns; resume it without patterns, or discard it first.",
                )
            self.lock_fd = take_install_lock(staging, name)
            sweep_incomplete(staging)
            # 4. Room for what is still missing.
            _check_disk(self.models_dir, total - finished_bytes(staging, planned), name)
        else:
            _check_disk(self.models_dir, total, name)
            if self.stop_reason is not None:  # stopped before anything was made
                self.emit("paused", done=0, total=total)
                return 0
            # 5. A new staging folder, locked before anything goes into it.
            self._create(staging)
            self.lock_fd = take_install_lock(staging, name)
            sweep_incomplete(staging)
        already = finished_bytes(staging, planned)
        record = {
            "status": "installing",
            "repo": repo,
            "sha": self.sha,
            "kind": classification.kind,
            "base": classification.base,
            "include": list(self.include),
            "exclude": list(self.exclude),
            "files": planned,
            "pid": os.getpid(),
            "started": _now(),
            "finished": None,
        }
        write_record(staging, record)
        self.emit(
            "plan",
            repo=repo,
            sha=self.sha,
            name=name,
            path=str(final),
            staging=str(staging),
            files=[{"path": path, "size": size} for path, size in planned.items()],
            total_bytes=total,
            missing_bytes=total - already,
            command=command_text(hf_command_line(repo, self.sha, self.include, self.exclude, final)),
        )
        log.info("installing %s@%s as %s: %d files, %d bytes, %d to fetch", repo, self.sha[:8], name,
                 len(planned), total, total - already)  # fmt: skip
        if self.stop_reason is not None:
            return self._pause(staging, planned, total)

        self._start_hf(repo, staging)
        progress = _Progress(self.emit, staging, planned, total, already)
        progress.tick(0, None, force=True)
        while True:
            code = self.hf.poll()  # first: a pause that comes once hf has exited 0 lets the install complete
            if code is not None:
                break
            if self.stop_reason is not None:
                return self._pause(staging, planned, total)
            progress.tick(self.hf_output.reconstructed, self.hf_output.transferred)
            time.sleep(POLL_SECONDS)
        self._join_readers()
        log.info("hf exited with status %d", code)
        if code != 0:
            if self.stop_reason is None and _killed_by_signal(code):
                # The app's SIGTERM reaches hf and this helper together; hf may have gone first.
                deadline = time.monotonic() + SIGNAL_EXIT_GRACE_SECONDS
                while self.stop_reason is None and time.monotonic() < deadline:
                    time.sleep(0.02)
            if self.stop_reason is not None:
                return self._pause(staging, planned, total)
        sweep_incomplete(staging)  # none is live once hf has exited
        if code != 0:
            raise self._hf_failure(code, repo)

        wrong = [path for path, size in planned.items() if _regular_size(staging / path) != size]
        if wrong:
            listed = ", ".join(wrong[:3]) + (f" and {len(wrong) - 3} more" if len(wrong) > 3 else "")
            verb = "is" if len(wrong) == 1 else "are"
            raise HubError(
                DOWNLOAD_FAILED,
                f"hf finished, but {_count(len(wrong), 'file')} {verb} missing or the wrong size: {listed}. "
                "Resume to fetch again.",
            )
        progress.finish()
        if os.path.lexists(final):
            raise HubError(ALREADY_INSTALLED, f"{name} appeared in the models folder during the install.")
        write_record(staging, {**record, "status": "complete", "finished": _now()})
        try:
            os.rename(staging, final)
        except OSError as e:
            raise HubError(INTERNAL, f"Qwartz couldn't rename {staging.name} to {name}: {e.strerror}.") from e
        try:
            os.unlink(final / INSTALL_LOCK)
        except FileNotFoundError:
            pass
        log.info("installed %s", final)
        self.emit("installed", path=str(final), name=name, bytes=total)
        return 0

    def _create(self, staging: Path) -> None:
        try:
            self.models_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise HubError(BAD_REQUEST, f"Qwartz couldn't use {self.models_dir} as the models folder: {e.strerror}.")
        try:
            staging.mkdir()
        except FileExistsError:  # another install made it just now
            raise HubError(BAD_REQUEST, _paused_elsewhere(staging)) from None
        except OSError as e:
            raise HubError(INTERNAL, f"Qwartz couldn't create {staging}: {e.strerror}.") from e

    # hf ---------------------------------------------------------------------------------------------------------

    def _hf_program(self) -> list[str]:
        if self.hf_command is not None:
            return self.hf_command
        spelled = os.environ.get(HF_COMMAND_ENV)
        if not spelled:
            return [sys.executable, "-m", "huggingface_hub.cli.hf"]
        try:
            program = json.loads(spelled)
        except ValueError:
            program = None
        if not (isinstance(program, list) and program and all(isinstance(w, str) and w for w in program)):
            raise HubError(INTERNAL, f"{HF_COMMAND_ENV} must be a JSON list of strings.")
        return program

    def _start_hf(self, repo: str, staging: Path) -> None:
        arguments = hf_command_line(repo, self.sha, self.include, self.exclude, staging)
        log.info("running %s --format json", command_text(arguments))
        try:
            # In this helper's process group (the app stops both with one killpg), holding the install lock too.
            # The working directory is "/", so `-m` can't import a module from wherever the helper was started.
            self.hf = subprocess.Popen(
                [*self._hf_program(), *arguments, "--format", "json"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=hf_environment(),
                pass_fds=(self.lock_fd,),
                cwd="/",
            )
        except OSError as e:
            raise HubError(INTERNAL, f"Qwartz couldn't start hf: {e.strerror or e}.") from e
        self.hf_output = _HfOutput()
        for target, stream, label in (
            (self.hf_output.read_stderr, self.hf.stderr, "hf-stderr"),
            (_drain_stdout, self.hf.stdout, "hf-stdout"),
        ):
            thread = threading.Thread(target=target, args=(stream,), name=label, daemon=True)
            thread.start()
            self.readers.append(thread)

    def _stop_hf(self) -> None:
        """Stop hf alone: it shares this helper's process group, which in-process callers share too."""
        hf = self.hf
        if hf is None or hf.poll() is not None:
            return
        log.info("stopping hf (pid %d)", hf.pid)
        hf.terminate()
        try:
            hf.wait(HF_STOP_SECONDS)
        except subprocess.TimeoutExpired:
            hf.kill()
            try:
                hf.wait(5)
            except subprocess.TimeoutExpired:
                log.error("hf (pid %d) didn't exit after SIGKILL", hf.pid)

    def _join_readers(self) -> None:
        for thread in self.readers:
            thread.join(2.0)

    def _close_readers(self) -> None:
        if self.hf is None:
            return
        self._join_readers()
        for thread, stream in zip(self.readers, (self.hf.stderr, self.hf.stdout), strict=False):
            if not thread.is_alive() and stream is not None:
                stream.close()

    def _pause(self, staging: Path, planned: dict[str, int], total: int) -> int:
        log.info("pausing the install in %s (%s)", staging.name, self.stop_reason)
        self._stop_hf()
        self._join_readers()
        sweep_incomplete(staging)  # hf has exited: none is live; finished files, the record and the lock stay
        self.emit("paused", done=finished_bytes(staging, planned), total=total)
        return 0

    def _hf_failure(self, code: int, repo: str) -> HubError:
        """hf's last `Error: …` line as the error (PROTOCOL, install, Failure)."""
        output = self.hf_output
        line = output.last_error if output is not None else None
        if line is not None:
            lowered = line.lower()
            if "access denied" in lowered:
                return HubError(
                    GATED,
                    f"{line} Ask for access at https://huggingface.co/{repo}, then resume the install signed in "
                    "with that account.",
                )
            if HF_NOT_FOUND.match(line):
                return HubError(NOT_FOUND, line)
            detail = line  # "Local entry not found. …" included: the repo is there, and Resume may finish it
        elif output is not None and output.last_line is not None:  # a traceback: its last line names the error
            detail = output.last_line
        elif code < 0:
            detail = f"it was stopped by signal {-code}."
        else:
            detail = f"it exited with status {code}."
        detail = detail if detail.endswith((".", "!", "?")) else detail + "."
        return HubError(DOWNLOAD_FAILED, f"hf download failed: {detail} Resume to try again; finished files are kept.")

    # Stopping: signals and stdin --------------------------------------------------------------------------------

    def _catch_signals(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        for signum in (signal.SIGTERM, signal.SIGINT):
            self.previous_handlers[signum] = signal.signal(signum, self._on_signal)

    def _on_signal(self, signum: int, frame) -> None:
        self.stop_reason = signal.Signals(signum).name

    def _restore_signals(self) -> None:
        for signum, previous in self.previous_handlers.items():
            signal.signal(signum, previous if previous is not None else signal.SIG_DFL)
        self.previous_handlers.clear()

    def _watch_stdin(self) -> None:
        fd = _pipe_fd(self.stdin)
        if fd is None:
            return
        self.watcher = threading.Thread(target=self._wait_for_eof, args=(fd,), name="install-stdin", daemon=True)
        self.watcher.start()

    def _wait_for_eof(self, fd: int) -> None:
        """Read stdin until EOF (the app quit or died), then ask for a pause. Polls, so it ends with the install."""
        while not self.finished:
            try:
                ready, _, _ = select.select([fd], [], [], 0.2)
                if ready and not os.read(fd, 65536):
                    log.info("stdin closed")
                    self.stop_reason = "stdin closed"
                    return
            except (OSError, ValueError):  # closed under us
                return


# The install lock (PROTOCOL, install, "The install lock") -----------------------------------------------------------


def take_install_lock(staging: Path, name: str) -> int:
    """Take the exclusive `flock` on the staging folder's `.qwartz-install.lock`, first stopping a live attempt
    that holds it, and write this helper's pid into it. Returns the descriptor, which keeps the lock until it is
    closed (and while an `hf` that inherited it runs). Raises HubError(internal) when the holder can't be
    stopped."""
    path = staging / INSTALL_LOCK
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644)
    except OSError as e:
        raise HubError(INTERNAL, f"Qwartz couldn't open the install lock in {staging.name}: {e.strerror}.") from e
    try:
        if not _try_lock(fd):
            stop_live_attempt(fd, name)
        os.ftruncate(fd, 0)
        os.pwrite(fd, f"{os.getpid()}\n".encode(), 0)
    except BaseException:
        os.close(fd)
        raise
    return fd


def stop_live_attempt(fd: int, name: str) -> None:
    """Stop whatever holds the lock on `fd`'s file (a helper from an earlier attempt, or an `hf` that outlived it)
    and return once the lock is taken on `fd`. The pid comes from the lock file, which its holder wrote: never this
    process, never this process's own group, never pid 0 or 1. A pid that leads its process group, or that no
    process has any more (its group can live on in an `hf` that outlived it), is signalled as a group; any other
    pid alone. SIGTERM, then SIGKILL after STOP_TERM_SECONDS.

    The lock is tried again for LOCK_RETRY_SECONDS before the pid is read: a scan's probe holds a shared lock only
    for an instant, and a new holder takes the lock an instant before it writes its pid over a stale one."""
    deadline = time.monotonic() + LOCK_RETRY_SECONDS
    while time.monotonic() < deadline:
        time.sleep(0.02)
        if _try_lock(fd):
            return
    deadline = time.monotonic() + PID_WAIT_SECONDS
    while (pid := _read_pid(fd)) is None:  # the holder has only just taken the lock
        if _try_lock(fd):
            return
        if time.monotonic() >= deadline:
            raise HubError(INTERNAL, _still_running(name))
        time.sleep(0.05)
    log.info("an earlier install of %s is still running (pid %d): stopping it", name, pid)
    for signum, seconds in ((signal.SIGTERM, STOP_TERM_SECONDS), (signal.SIGKILL, STOP_KILL_SECONDS)):
        _signal_attempt(pid, signum)
        deadline = time.monotonic() + seconds
        while True:
            if _try_lock(fd):
                log.info("the earlier install stopped")
                return
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
    raise HubError(INTERNAL, _still_running(name))


def _signal_attempt(pid: int, signum: int) -> None:
    if pid <= 1 or pid == os.getpid():
        log.warning("the install lock names pid %d, which Qwartz never signals", pid)
        return
    try:
        leads = os.getpgid(pid) == pid
        exists = True
    except ProcessLookupError:
        leads, exists = False, False
    except PermissionError:
        leads, exists = False, True
    try:
        if leads or not exists:
            if pid == os.getpgrp():
                log.warning("pid %d leads this helper's own process group: not signalled", pid)
                return
            os.killpg(pid, signum)
        else:
            os.kill(pid, signum)
    except ProcessLookupError:
        pass
    except PermissionError:
        log.warning("not allowed to signal pid %d", pid)


def _try_lock(fd: int) -> bool:
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    except OSError as e:
        raise HubError(INTERNAL, f"Qwartz couldn't lock the install: {e.strerror}.") from e
    return True


def _empty_lock(fd: int) -> None:
    """Empty the lock file while the lock is still held, as a helper that exits cleanly does: its pid would be
    stale once the lock is released."""
    try:
        os.ftruncate(fd, 0)
    except OSError as e:
        log.warning("couldn't empty the install lock: %s", e.strerror)


def _read_pid(fd: int) -> int | None:
    try:
        text = os.pread(fd, 32, 0).decode("ascii", errors="replace").strip()
    except OSError:
        return None
    return int(text) if text.isdecimal() and int(text) > 1 else None


def _still_running(name: str) -> str:
    return f"An earlier install of {name} is still running and couldn't be stopped."


# Files in the staging folder ----------------------------------------------------------------------------------------


def incomplete_files(staging: Path) -> list[Path]:
    """Every `*.incomplete` file under the staging folder's `.cache/huggingface/download/`, at any depth."""
    found: list[Path] = []
    for directory, _, names in os.walk(staging / ".cache" / "huggingface" / "download"):  # never follows links
        for name in names:
            if name.endswith(".incomplete"):
                path = Path(directory, name)
                try:
                    if stat.S_ISREG(os.lstat(path).st_mode):
                        found.append(path)
                except OSError:
                    continue
    return found


def sweep_incomplete(staging: Path) -> int:
    """Delete the `.incomplete` files `hf` attempts left: only while this helper holds the install lock and no `hf`
    of its own runs, so none belongs to a live download. huggingface_hub never sweeps them itself (RECON §17)."""
    removed = 0
    for path in incomplete_files(staging):
        try:
            path.unlink()
            removed += 1
        except FileNotFoundError:
            continue
        except OSError as e:
            log.warning("couldn't remove %s: %s", path.name, e.strerror)
    if removed:
        log.info("removed %s left by an earlier attempt", _count(removed, "unfinished file"))
    return removed


def finished_bytes(staging: Path, planned: dict[str, int]) -> int:
    """The planned files already present at their full size."""
    return sum(size for path, size in planned.items() if _regular_size(staging / path) == size)


def disk_bytes(staging: Path, planned: dict[str, int]) -> int:
    """Bytes in the staging folder so far: the planned files (each up to its size) plus every `.incomplete`, but
    no other `.cache` file. Files are looked at before the `.incomplete` ones, so a file renamed into place
    between the two looks is missed once rather than counted twice."""
    total = 0
    for path, size in planned.items():
        present = _regular_size(staging / path)
        if present:
            total += min(present, size)
    for path in incomplete_files(staging):
        try:
            total += os.lstat(path).st_size
        except OSError:
            continue
    return total


def write_record(staging: Path, record: dict) -> None:
    """The install record, replaced in one step (a reader never sees half of it)."""
    target = staging / INSTALL_RECORD
    temporary = staging / (INSTALL_RECORD + ".tmp")
    data = (json.dumps(record, indent=1, ensure_ascii=False) + "\n").encode()
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, target)
    except OSError as e:
        raise HubError(INTERNAL, f"Qwartz couldn't write the install record in {staging.name}: {e.strerror}.") from e


def _regular_size(path: Path) -> int | None:
    try:
        info = os.lstat(path)
    except OSError:
        return None
    return info.st_size if stat.S_ISREG(info.st_mode) else None


# hf's output --------------------------------------------------------------------------------------------------------

# hf 1.33 draws two byte bars (RECON §17), with sizes by tqdm's format_sizeof (powers of 1000, three digits):
# - the reconstruction bar, the bytes written to disk, "Reconstructing (incomplete total...): … 268MB /  600MB",
#   or the fake hf's own "1234B / 5000B": a count with "B / …B" after it; it moves only when xet flushes;
# - the transfer bar, the bytes received from the network, "Downloading bytes: █████     |  305MB, 18.5MB/s": a count
#   after the bar, with no total; it moves several times a second.
# The files bar ("Fetching 16 files … 8/16") is neither.
PROGRESS_LINE = re.compile(r"(\d+(?:\.\d+)?)\s*([kMGTPEZY]?)B\s*/\s*\d+(?:\.\d+)?\s*[kMGTPEZY]?B")
TRANSFER_LINE = re.compile(r"Downloading bytes:[^|]*\|\s*(\d+(?:\.\d+)?)\s*([kMGTPEZY]?)B(?!\s*/)")
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
SIZE_PREFIXES = "kMGTPEZY"


def parse_progress(text: str) -> int | None:
    """The bytes written to disk in one line of hf's stderr (its reconstruction bar), or None when it isn't that."""
    return _bytes(PROGRESS_LINE.search(ANSI_ESCAPE.sub("", text)))


def parse_transfer(text: str) -> int | None:
    """The bytes received from the network in one line of hf's stderr (its transfer bar), or None when it isn't
    that."""
    return _bytes(TRANSFER_LINE.search(ANSI_ESCAPE.sub("", text)))


def _bytes(match: re.Match | None) -> int | None:
    if match is None:
        return None
    number, prefix = match.groups()
    scale = 1000 ** (SIZE_PREFIXES.index(prefix) + 1) if prefix else 1
    return round(float(number) * scale)


class _HfOutput:
    """hf's stderr, read on a thread of its own: the bytes its two byte bars show (this run's only: files already in
    place aren't counted), the last `Error: …` line, and the last other line, which is logged. `transferred` is None
    until a transfer bar has been seen; it is the bar's latest count, which drops when an HTTP retry starts a file
    over (`file_download.py:416`)."""

    def __init__(self):
        self.reconstructed = 0
        self.transferred: int | None = None
        self.last_error: str | None = None
        self.last_line: str | None = None

    def read_stderr(self, stream) -> None:
        pending = b""
        try:
            while chunk := stream.read1(65536):
                pending += chunk
                *lines, pending = re.split(rb"[\r\n]", pending)
                for line in lines:
                    self._line(line)
                if len(pending) > 65536:  # a line that never ends
                    self._line(pending)
                    pending = b""
        except (OSError, ValueError):
            pass
        if pending:
            self._line(pending)

    def _line(self, raw: bytes) -> None:
        text = ANSI_ESCAPE.sub("", raw.decode("utf-8", errors="replace")).strip()
        if not text:
            return
        transferred, reconstructed = parse_transfer(text), parse_progress(text)
        if transferred is not None:
            self.transferred = transferred
        if reconstructed is not None:
            self.reconstructed = max(self.reconstructed, reconstructed)
        if transferred is not None or reconstructed is not None or "|" in text:  # a progress bar
            return
        if text.startswith("Error:"):
            self.last_error = text.removeprefix("Error:").strip()
        self.last_line = text
        log.info("hf: %s", scrub(text[:500]))


def _drain_stdout(stream) -> None:
    """hf's stdout: `{"path": …}` with `--format json`. Logged, nothing more."""
    try:
        for line in stream:
            text = line.decode("utf-8", errors="replace").strip()
            if text:
                log.info("hf: %s", scrub(text[:500]))
    except (OSError, ValueError):
        pass


class _Progress:
    """`progress` events (PROTOCOL, install, Progress). `done` follows what was already in place plus the bytes hf
    has received from the network this run (its transfer bar), plus `offset`. It is never less than the bytes in the
    staging folder, or than what was in place plus the bytes hf has written this run (its reconstruction bar), which
    move only when xet flushes. Never more than `total`, never going down, at most every PROGRESS_SECONDS, and at
    least every HEARTBEAT_SECONDS. `bytes_per_s` is the transfer bar's rate over RATE_WINDOW_SECONDS (`done`'s while
    hf shows no transfer bar).

    xet compresses, so the transfer bar falls behind the files' bytes by a share of every byte fetched, a gap that
    grows for the whole run. A flush that brings the disk up to the true count would then hold `done` until the
    transfer bar made up the whole gap, a stall that grows with the install. `offset` is the largest amount the disk
    has been ahead of the transfer count: it only rises, and never past the bytes really received. It ratchets on
    the disk alone, not the reconstruction bar: an HTTP retry that starts a file over takes the bytes back from both
    bars and truncates the file (`file_download.py:404-416`), but `_HfOutput` keeps the reconstruction bar's highest
    count, which would count the retried bytes twice."""

    def __init__(
        self, emit: Emit, staging: Path, planned: dict[str, int], total: int, already: int, clock=time.monotonic
    ):
        self.emit = emit
        self.staging = staging
        self.planned = planned
        self.total = total
        self.already = already
        self.clock = clock
        self.done: int | None = None
        self.received: int | None = None  # the transfer bar's count, once there is one
        self.offset = 0  # the most the disk has been ahead of what was in place plus `received`
        self.sent_at: float | None = None
        self.samples: deque[tuple[float, int, int]] = deque()  # (time, done, received) of each event sent

    def tick(self, written: int, received: int | None, force: bool = False) -> None:
        """`written` is the reconstruction bar's count, `received` the transfer bar's (None until hf shows one)."""
        now = self.clock()
        if not force and self.sent_at is not None and now - self.sent_at < PROGRESS_SECONDS:
            return
        if received is not None:
            self.received = received
        disk = disk_bytes(self.staging, self.planned)
        sources = [self.done or 0, self.already + written, disk]
        if self.received is not None:
            self.offset = max(self.offset, disk - (self.already + self.received))
            sources.append(self.already + self.received + self.offset)
        done = min(self.total, max(sources))
        quiet = self.sent_at is not None and now - self.sent_at < HEARTBEAT_SECONDS
        if not force and done == self.done and quiet:
            return
        self._send(done, now)

    def finish(self) -> None:
        """The last progress, `done == total`, keeping the interval."""
        if self.done == self.total:
            return
        if self.sent_at is not None:
            wait = PROGRESS_SECONDS - (self.clock() - self.sent_at)
            if wait > 0:
                time.sleep(wait)
        self._send(self.total, self.clock())

    def _send(self, done: int, now: float) -> None:
        received = self.received or 0
        self.samples.append((now, done, received))
        while len(self.samples) > 1 and now - self.samples[0][0] > RATE_WINDOW_SECONDS:
            self.samples.popleft()
        then, done_then, received_then = self.samples[0]
        moved = received - received_then if self.received is not None else done - done_then
        rate = max(0, moved) / (now - then) if now > then else 0.0
        self.done, self.sent_at = done, now
        self.emit("progress", done=done, total=self.total, bytes_per_s=round(float(rate), 1))


# Checks -------------------------------------------------------------------------------------------------------------


def _check_arguments(
    repo: str, sha: str, name: str | None, include: Sequence[str], exclude: Sequence[str]
) -> None:
    if not is_repo_id(repo):
        raise HubError(BAD_REQUEST, f"{repo!r} isn't a repo id like org/name.")
    if not COMMIT.fullmatch(sha):
        raise HubError(BAD_REQUEST, "--revision must be the full 40-character commit sha that inspect gives.")
    if name is not None and not _plain_folder_name(name):
        raise HubError(BAD_REQUEST, f"--name must be a plain folder name that doesn't start with a dot, not {name!r}.")
    for option, patterns in (("--include", include), ("--exclude", exclude)):
        for pattern in patterns:
            if not _usable_pattern(pattern):
                raise HubError(BAD_REQUEST, f"An {option} pattern can't be empty or start with a dash: {pattern!r}.")


def _plain_folder_name(name: str) -> bool:
    return (
        bool(name)
        and "/" not in name
        and "\x00" not in name
        and not name.startswith(".")
        and len(name.encode("utf-8", errors="replace")) <= 200
    )


def _check_installable(repo: str, classification: Classification, files: Sequence[RepoFile]) -> None:
    """What `install` refuses (PROTOCOL, install, Order 1): what Qwartz can't run, a built-in image model (it goes
    to the Hugging Face cache through the image worker's `download`), and a repo whose files would land on the
    names Qwartz keeps for itself."""
    if classification.kind not in ("chat", "image"):
        raise HubError(UNSUPPORTED, classification.reason or REASON_CANT_TELL)
    if classification.kind == "image" and classification.builtin in registry.MODELS:
        label = registry.MODELS[classification.builtin].label
        raise HubError(
            UNSUPPORTED,
            f"{label} is built in: download it from the built-in models, which keeps it in the Hugging Face cache.",
        )
    for f in files:
        parts = f.path.split("/")
        if f.path.startswith("/") or any(part in ("", ".", "..") for part in parts):
            raise HubError(INTERNAL, f"Hugging Face listed a file Qwartz can't place: {f.path!r}.")
        top = _folded(parts[0])
        if top.startswith(RESERVED_PREFIX) or top == RESERVED_FOLDER:
            raise HubError(UNSUPPORTED, f"{repo} holds {f.path}, where Qwartz keeps its own install records.")


def _folded(name: str) -> str:
    """`name` as a volume that ignores case and Unicode normalization (macOS's APFS and HFS+) compares it: Unicode's
    canonical caseless form, NFD(casefold(NFD(name))). Two names with the same folded form can be one path."""
    return unicodedata.normalize("NFD", unicodedata.normalize("NFD", name).casefold())


def _paused_patterns(
    staging: Path, repos: Sequence[str], sha: str
) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """The `include` and `exclude` of the paused install of this repo (any of the ids in `repos`) at this commit in
    `staging`, or None when it isn't one: not a folder, no record or an unreadable one, another repo or commit, or
    patterns that aren't lists of patterns an install takes."""
    if staging.is_symlink() or not staging.is_dir():
        return None
    record = read_install_record(staging)
    if record is None:
        return None
    recorded = record.get("repo")
    ids = {r.casefold() for r in repos}
    if not (isinstance(recorded, str) and recorded.casefold() in ids and record.get("sha") == sha):
        return None
    include, exclude = record.get("include"), record.get("exclude")
    for patterns in (include, exclude):
        if not isinstance(patterns, list) or not all(_usable_pattern(p) for p in patterns):
            return None
    return tuple(include), tuple(exclude)


def _usable_pattern(pattern: object) -> bool:
    return isinstance(pattern, str) and bool(pattern) and not pattern.startswith("-")


def _paused_elsewhere(staging: Path) -> str:
    return f"Another install is paused in {staging.name}; resume or discard it first."


def _check_disk(models_dir: Path, missing: int, name: str) -> None:
    """The volume holding the models folder needs the missing bytes plus DISK_MARGIN_BYTES free."""
    probe = models_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        free = shutil.disk_usage(probe).free
    except OSError as e:
        raise HubError(INTERNAL, f"Qwartz couldn't read the free space on {probe}: {e.strerror}.") from e
    if missing + DISK_MARGIN_BYTES > free:
        raise HubError(
            DISK_FULL,
            f"Not enough disk space for {name}: it needs {_gb(missing)} plus {_gb(DISK_MARGIN_BYTES)} to spare, "
            f"and {_gb(free)} is free. Free up space, then try again.",
        )


def _pipe_fd(stream) -> int | None:
    """`stream`'s descriptor when it is a pipe or a socket, the kind whose EOF means the app has gone. Not for
    /dev/null, a file, a terminal or an object without a real descriptor."""
    if stream is None:
        return None
    try:
        fd = stream.fileno()
        mode = os.fstat(fd).st_mode
    except (AttributeError, OSError, ValueError):  # io.UnsupportedOperation is both
        return None
    return fd if stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode) else None


def hf_environment() -> dict[str, str]:
    """The helper's environment for hf, without agent detection and with byte progress on a pipe."""
    environment = {k: v for k, v in os.environ.items() if k not in AGENT_VARIABLES}
    environment.update(PROGRESS_SETTINGS)
    return environment


def _killed_by_signal(code: int) -> bool:
    return code < 0 or code in {128 + s for s in (signal.SIGTERM, signal.SIGINT, signal.SIGKILL)}


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _gb(n: int) -> str:
    return f"{n / 1e9:.1f} GB"


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"
