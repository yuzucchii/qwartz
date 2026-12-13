"""Weight downloads: free-disk check, byte progress, reliable cancel, and a manifest per complete snapshot.

Weights go to the standard Hugging Face cache, so mflux and other tools share them. The transfer itself
runs in a child process (`python -m qwartz.downloads`) that reports progress as JSON lines on its
stdout. Cancel terminates the child. That's the only reliable stop, because hf_xet calls the progress
callback from Rust and has no per-download abort.

huggingface_hub 1.33 never resumes: each attempt writes a file to a new `<blob>.<uuid>.incomplete`, and
it only deletes that file itself when Python unwinds. A killed child can't unwind, so the worker sweeps
what the attempt left. Files that finished stay, so a retry fetches only what is still missing.

A snapshot only counts as complete when every file in its plan is in the pinned snapshot folder at the
expected size. The plan is saved as a manifest in Qwartz's own cache (never in the HF cache). That's
what lets a complete checkpoint load offline.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from huggingface_hub.constants import HF_HUB_CACHE

from qwartz.protocol import ErrorCode, ProtocolError

log = logging.getLogger("qwartz.downloads")

MANIFEST_DIR = Path.home() / "Library" / "Caches" / "qwartz" / "manifests"
DISK_MARGIN_BYTES = 2 * 1024**3  # keep this much free after a download
POLL_SECONDS = 0.2
STOP_GRACE_SECONDS = 3.0  # after SIGTERM, before SIGKILL
STALE_INCOMPLETE_SECONDS = 3600.0  # an .incomplete file untouched this long belongs to no live download
CHILD_REPORT_SECONDS = 0.2
_DISK_BAR = "huggingface_hub.snapshot_download"  # snapshot_download's bar for bytes written to disk

Progress = Callable[[int, int], None]


def repo_cache_dir(repo: str) -> Path:
    return Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}"


def snapshot_path(repo: str, revision: str) -> Path:
    return repo_cache_dir(repo) / "snapshots" / revision


def resolve_revision(repo: str, revision: str | None) -> str | None:
    """A pinned revision as is; for an unpinned repo, the commit the cache last fetched for main."""
    if revision is not None:
        return revision
    ref = repo_cache_dir(repo) / "refs" / "main"
    return ref.read_text().strip() if ref.is_file() else None


def manifest_path(repo: str, revision: str) -> Path:
    return MANIFEST_DIR / f"{repo.replace('/', '--')}@{revision}.json"


def _manifest_files(repo: str, revision: str) -> dict[str, int] | None:
    try:
        return json.loads(manifest_path(repo, revision).read_text())["files"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def is_complete(repo: str, revision: str | None) -> bool:
    revision = resolve_revision(repo, revision)
    files = _manifest_files(repo, revision) if revision else None
    if not files:
        return False
    snapshot = snapshot_path(repo, revision)
    for name, size in files.items():
        path = snapshot / name
        if not path.is_file() or (size and path.stat().st_size != size):
            return False
    return True


def fetch(
    repo: str,
    revision: str | None,
    patterns: list[str],
    on_progress: Progress,
    check_cancel: Callable[[], None],
) -> tuple[Path, int]:
    """Make sure the weights are complete on disk; return (snapshot folder, total bytes).

    on_progress(done, total) is only called when bytes need fetching. It and check_cancel() run on the
    calling thread, and either may raise to cancel, which terminates the child process.
    """
    _sweep_incomplete(repo, older_than=STALE_INCOMPLETE_SECONDS)
    known = resolve_revision(repo, revision)
    if known and is_complete(repo, known):
        return snapshot_path(repo, known), sum((_manifest_files(repo, known) or {}).values())

    from huggingface_hub import snapshot_download

    with _hub_errors(repo):
        plan = snapshot_download(repo_id=repo, revision=revision, allow_patterns=patterns, dry_run=True)
    if not plan:
        raise ProtocolError(ErrorCode.MODEL_MISSING, f"{repo} has no files matching the model's weight patterns.")
    commit = plan[0].commit_hash
    total = sum(info.file_size or 0 for info in plan)
    missing = sum(info.file_size or 0 for info in plan if info.will_download)
    log.info("weights %s@%s: %d files, %.2f GB, %.2f GB to fetch", repo, commit[:8], len(plan), total / 1e9, missing / 1e9)
    if missing:
        _check_disk(missing)
        on_progress(total - missing, total)
        before = set(_incomplete_files(repo))
        try:
            _run_child(repo, commit, patterns, total - missing, total, on_progress, check_cancel)
        except BaseException:
            _sweep_incomplete(repo, keep=before)
            raise
        on_progress(total, total)

    _write_manifest(repo, commit, {info.filename: info.file_size or 0 for info in plan})
    if not is_complete(repo, commit):
        raise ProtocolError(ErrorCode.DOWNLOAD_FAILED, f"{repo}: the download finished but files are missing. Try again.")
    return snapshot_path(repo, commit), total


def _run_child(
    repo: str, commit: str, patterns: list[str], already: int, total: int, on_progress: Progress, check_cancel: Callable[[], None]
) -> None:
    # stderr is inherited: the child's logs and tracebacks land in the worker's log.
    child = subprocess.Popen(
        _child_command(repo, commit, patterns), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, start_new_session=True
    )
    lines: queue.Queue[bytes | None] = queue.Queue()

    def pump() -> None:
        for line in child.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=pump, name="download-child-reader", daemon=True).start()
    last: dict = {}
    try:
        while True:
            check_cancel()
            try:
                line = lines.get(timeout=POLL_SECONDS)
            except queue.Empty:
                continue
            if line is None:
                break
            try:
                last = json.loads(line)
            except ValueError:
                continue
            if "done" in last:
                on_progress(min(already + int(last["done"]), total), total)
        code = child.wait()
    except BaseException:
        _stop(child)
        raise
    if code != 0:
        if "error" in last:
            raise ProtocolError(ErrorCode(last["error"]), last.get("message") or f"Downloading {repo} failed.")
        raise ProtocolError(ErrorCode.DOWNLOAD_FAILED, f"Downloading {repo} failed (download process exit {code}).")


def _incomplete_files(repo: str) -> list[Path]:
    return list((repo_cache_dir(repo) / "blobs").glob("*.incomplete"))


def _sweep_incomplete(repo: str, *, keep: set[Path] = frozenset(), older_than: float | None = None) -> None:
    """Delete temp files that no download will ever reuse (see the module docstring)."""
    now = time.time()
    for path in _incomplete_files(repo):
        try:
            if path in keep or (older_than is not None and now - path.stat().st_mtime < older_than):
                continue
            path.unlink()
            log.info("removed leftover %s", path.name)
        except FileNotFoundError:
            continue


def _child_command(repo: str, commit: str, patterns: list[str]) -> list[str]:
    return [sys.executable, "-m", "qwartz.downloads", repo, commit, json.dumps(patterns)]


def _stop(child: subprocess.Popen) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if child.poll() is not None:
            return
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            return
        try:
            child.wait(timeout=STOP_GRACE_SECONDS)
            return
        except subprocess.TimeoutExpired:
            continue


def _check_disk(needed: int) -> None:
    cache = Path(HF_HUB_CACHE)
    cache.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(cache).free
    if needed + DISK_MARGIN_BYTES > free:
        raise ProtocolError(
            ErrorCode.DISK_FULL,
            f"Not enough disk space: the download needs {needed / 1e9:.1f} GB plus "
            f"{DISK_MARGIN_BYTES / 1e9:.0f} GB headroom, and {free / 1e9:.1f} GB is free.",
        )


def _write_manifest(repo: str, revision: str, files: dict[str, int]) -> None:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    path = manifest_path(repo, revision)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"repo": repo, "revision": revision, "files": files}, indent=1))
    tmp.replace(path)


class _hub_errors:
    """Turn Hugging Face failures into protocol errors with a message the user can act on."""

    def __init__(self, repo: str):
        self.repo = repo

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        from huggingface_hub.errors import (
            GatedRepoError,
            HfHubHTTPError,
            LocalEntryNotFoundError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        )

        if exc is None or isinstance(exc, ProtocolError):
            return False
        if isinstance(exc, (RepositoryNotFoundError, RevisionNotFoundError)):
            raise ProtocolError(ErrorCode.MODEL_MISSING, f"{self.repo} (or its pinned revision) was not found on Hugging Face.") from exc
        if isinstance(exc, GatedRepoError):
            raise ProtocolError(ErrorCode.DOWNLOAD_FAILED, f"{self.repo} is gated: accept its license on Hugging Face and log in with `hf auth login`.") from exc
        if isinstance(exc, LocalEntryNotFoundError):
            raise ProtocolError(ErrorCode.DOWNLOAD_FAILED, f"Could not reach Hugging Face to download {self.repo}. Are you offline?") from exc
        if isinstance(exc, (HfHubHTTPError, ConnectionError, TimeoutError)):
            raise ProtocolError(ErrorCode.DOWNLOAD_FAILED, f"Downloading {self.repo} failed: {exc}") from exc
        return False


# Child process ---------------------------------------------------------------------------------


def _child_main(argv: list[str]) -> int:
    """`python -m qwartz.downloads REPO COMMIT PATTERNS_JSON`: download, printing JSON progress lines."""
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)  # anything else that writes to stdout goes to the log
    sys.stdout = sys.stderr
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    repo, commit, patterns = argv[0], argv[1], json.loads(argv[2])

    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import tqdm as hf_tqdm

    lock = threading.Lock()
    state = {"done": 0, "sent": 0.0}

    def report(force: bool = False) -> None:
        now = time.monotonic()
        if force or now - state["sent"] >= CHILD_REPORT_SECONDS:
            state["sent"] = now
            out.write(json.dumps({"done": state["done"]}) + "\n")

    class ByteProgress(hf_tqdm):
        """A silent bar that counts the bytes snapshot_download writes to disk."""

        def __init__(self, *args, **kwargs):
            self._counts = kwargs.get("name") == _DISK_BAR
            kwargs["disable"] = True
            super().__init__(*args, **kwargs)

        def update(self, n=1):
            if self._counts and n:
                with lock:
                    state["done"] += int(n)
                    report()
            return super().update(n)

    try:
        with _hub_errors(repo):
            snapshot_download(repo_id=repo, revision=commit, allow_patterns=patterns, tqdm_class=ByteProgress)
    except ProtocolError as error:
        out.write(json.dumps({"error": str(error.code), "message": error.message}) + "\n")
        return 1
    with lock:
        report(force=True)
    return 0


if __name__ == "__main__":
    code = _child_main(sys.argv[1:])
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
