"""The hub helper's install (docs/PROTOCOL.md, Hub helper, install), against a fake `hf` (tests/fake_hf.py).

A synthetic repo, `qwartz-test/tiny-chat-4bit`, is recorded the way `--fake` reads repos (info.json and files/),
with two 60 kB shards. `install(...)` runs in-process where it can. The tests about signals, stdin and process
groups run the helper as a program (`python -m qwartz.hub --fake … install …`), as the app does. Nothing here
touches the network, the user's token or the user's models folder.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from conftest import flock_held_by_another_process

from qwartz import catalog, hub, hub_install
from qwartz.catalog import INSTALL_RECORD

FAKE_HF = Path(__file__).with_name("fake_hf.py")
FIXTURES = Path(__file__).parent / "fixtures" / "hub"
REPO = "qwartz-test/tiny-chat-4bit"
SHA = "0123456789abcdef0123456789abcdef01234567"
NAME = "tiny-chat-4bit"
SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
SHARD_BYTES = 60_000
FAST = {"chunk": 16384, "delay": 0.0}
STEADY = {"chunk": 4096, "delay": 0.02}  # about 0.3 s a shard: a few progress events
SLOW = {"chunk": 4096, "delay": 0.03}  # about 0.45 s a shard: time to stop it midway
# hf 1.33's two bars: a transfer line every 0.05 s, while a shard reaches the disk in one flush after about 1.5 s.
XET = {"bars": "xet", "chunk": 2048, "delay": 0.05}
XET_RATE = 2048 / 0.05  # bytes a second on the network, at best
AGENT_VARIABLES = ("AI_AGENT", "AGENT", "CLAUDECODE", "CLAUDE_CODE")
GIB = 1024**3
PROGRESS_SECONDS = hub_install.PROGRESS_SECONDS  # the real interval, before `quick` shortens it

# Holds the install lock the way a helper does (exclusive flock, its pid in the file) and sleeps.
STAND_IN = (
    "import fcntl, os, sys, time\n"
    "fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT)\n"
    "fcntl.flock(fd, fcntl.LOCK_EX)\n"
    "os.ftruncate(fd, 0)\n"
    "os.write(fd, f'{os.getpid()}\\n'.encode())\n"
    "print('locked', flush=True)\n"
    "time.sleep(60)\n"
)


class FakeHub:
    """The synthetic repo as `--fake` reads it, the fake hf's plan, and what the fake hf logged."""

    def __init__(self, root: Path):
        self.root = root / "hub"
        folder = self.root / REPO.replace("/", "--")
        self.source = folder / "files"
        self.source.mkdir(parents=True)
        config = {"model_type": "llama", "quantization": {"group_size": 64, "bits": 4}}
        index = {"metadata": {}, "weight_map": {"layers.0.weight": SHARDS[0], "layers.1.weight": SHARDS[1]}}
        contents = {
            ".gitattributes": "*.safetensors filter=lfs diff=lfs merge=lfs -text\n",
            "config.json": json.dumps(config),
            "model.safetensors.index.json": json.dumps(index),
            "modeling_tiny.py": "raise SystemExit('never run')\n",
            "tokenizer.json": json.dumps({"version": "1.0"}),
        }
        for path, text in contents.items():
            (self.source / path).write_text(text)
        self.files = {path: len(text.encode()) for path, text in contents.items()}
        self.files.update(dict.fromkeys(SHARDS, SHARD_BYTES))
        info = {
            "id": REPO, "sha": SHA, "library_name": "mlx", "pipeline_tag": "text-generation", "gated": False,
            "tags": ["mlx", "safetensors", "llama", "text-generation", "license:mit"], "cardData": {"license": "mit"},
            "siblings": [{"rfilename": path, "size": size} for path, size in sorted(self.files.items())],
        }  # fmt: skip
        (folder / "info.json").write_text(json.dumps(info))
        self.plan_path = root / "fake-hf-plan.json"
        self.log_path = root / "fake-hf-log.jsonl"
        self.set_plan(**FAST)

    @property
    def planned(self) -> dict[str, int]:
        """What install fetches: every file but *.py."""
        return {path: size for path, size in self.files.items() if not path.endswith(".py")}

    @property
    def total(self) -> int:
        return sum(self.planned.values())

    def set_plan(self, fail: str | None = None, **speed) -> None:
        plan = {"files": self.files, "fail": fail, "source": str(self.source), "log": str(self.log_path), **speed}
        self.plan_path.write_text(json.dumps(plan))

    def log(self) -> list[dict]:
        try:
            return [json.loads(line) for line in self.log_path.read_text().splitlines()]
        except FileNotFoundError:
            return []

    def runs(self) -> list[dict]:
        return [entry for entry in self.log() if entry["event"] == "start"]

    def wrote(self, pid: int | None = None) -> list[str]:
        return [e["path"] for e in self.log() if e["event"] == "wrote" and pid in (None, e["pid"])]


class Events(list):
    """An emit function: keeps each event, the time it came, and can act on it as it comes."""

    def __init__(self, on_event=None):
        super().__init__()
        self.times: list[float] = []
        self.on_event = on_event

    def __call__(self, event: str, **fields) -> None:
        item = {"event": event, **fields}
        self.append(item)
        self.times.append(time.monotonic())
        if self.on_event is not None:
            self.on_event(item)

    def of(self, event: str) -> list[dict]:
        return [e for e in self if e["event"] == event]


@pytest.fixture(autouse=True)
def environment(tmp_path, monkeypatch):
    """No token variables, a token file that doesn't exist, and the fake hf in place of the real one."""
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGING_FACE_API", "HF_OIDC_RESOURCE", "TQDM_POSITION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "hf-home" / "token"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv(hub_install.HF_COMMAND_ENV, json.dumps([sys.executable, str(FAKE_HF)]))


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """Shorter polls and progress interval for in-process installs (the helper run as a program keeps its own)."""
    monkeypatch.setattr(hub_install, "POLL_SECONDS", 0.02)
    monkeypatch.setattr(hub_install, "PROGRESS_SECONDS", 0.05)


@pytest.fixture
def fake(tmp_path, monkeypatch) -> FakeHub:
    fake_hub = FakeHub(tmp_path)
    monkeypatch.setenv("FAKE_HF_PLAN", str(fake_hub.plan_path))
    return fake_hub


@pytest.fixture
def helpers(tmp_path, fake, models_dir):
    """Start the helper as a program, as the app does. Each one's stderr goes to a log file in tmp_path."""
    started: list[tuple[subprocess.Popen, Path]] = []

    def start(stdin=subprocess.PIPE) -> subprocess.Popen:
        log = tmp_path / f"helper-{len(started)}.log"
        argv = [
            sys.executable, "-m", "qwartz.hub", "--fake", str(fake.root), "install", "--repo", REPO,
            "--revision", SHA, "--models-dir", str(models_dir),
        ]  # fmt: skip
        with open(log, "wb") as err:
            proc = subprocess.Popen(argv, stdin=stdin, stdout=subprocess.PIPE, stderr=err, text=True)
        started.append((proc, log))
        proc.log = log  # type: ignore[attr-defined]
        return proc

    yield start
    for proc, _ in started:
        if proc.poll() is None:
            proc.kill()
            proc.wait(5)
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                stream.close()


def run_install(fake: FakeHub, models_dir: Path, events: Events | None = None, **options) -> tuple[int, Events]:
    events = events if events is not None else Events()
    options.setdefault("stdin", None)
    code = hub_install.install(hub.FixtureBackend(fake.root), REPO, SHA, models_dir, emit=events, **options)
    return code, events


def finish(proc: subprocess.Popen, timeout: float = 30.0) -> list[dict]:
    """The helper's events once it exits."""
    out = proc.stdout.read()
    proc.wait(timeout)
    return [json.loads(line) for line in out.splitlines()]


def wait_until(condition, proc: subprocess.Popen | None = None, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if proc is not None and proc.poll() is not None:
            raise AssertionError(f"the helper exited ({proc.returncode}): {proc.log.read_text()}")
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.02)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def record(
    repo: str = REPO, sha: str = SHA, status: str = "installing", files=None, pid: int = 4321, include=(), exclude=()
) -> str:
    return json.dumps({
        "status": status, "repo": repo, "sha": sha, "kind": "chat", "base": "llama", "include": list(include),
        "exclude": list(exclude), "files": files if files is not None else {}, "pid": pid,
        "started": "2026-12-13T10:00:00Z", "finished": "2026-12-13T10:05:00Z" if status == "complete" else None,
    })  # fmt: skip


def paused_folder(models_dir: Path, fake: FakeHub, name: str = NAME, **fields) -> Path:
    staging = models_dir / f"{hub.STAGING_PREFIX}{name}"
    staging.mkdir()
    (staging / INSTALL_RECORD).write_text(record(files=fake.planned, **fields))
    return staging


def replace_file(fake: FakeHub, path: str, text: str) -> None:
    """Give the fake repo's file (a new one, or one it has) these contents, with its size in the tree to match."""
    (fake.source / path).parent.mkdir(parents=True, exist_ok=True)
    (fake.source / path).write_text(text)
    fake.files[path] = len(text.encode())
    info_path = fake.root / REPO.replace("/", "--") / "info.json"
    info = json.loads(info_path.read_text())
    info["siblings"] = [{"rfilename": p, "size": size} for p, size in sorted(fake.files.items())]
    info_path.write_text(json.dumps(info))
    fake.set_plan(**FAST)


def incomplete_files(folder: Path) -> list[Path]:
    return [p for p in folder.rglob("*.incomplete") if p.is_file()]


def patterned(fake: FakeHub) -> dict[str, int]:
    """What `--include '*.json' --include 'model-*' --exclude 'tokenizer*'` fetches."""
    return {
        p: s
        for p, s in fake.planned.items()
        if (p.endswith(".json") or p.startswith("model-")) and not p.startswith("tokenizer")
    }


INCLUDE, EXCLUDE = ["*.json", "model-*"], ["tokenizer*"]


# The record, the plan, progress and the rename ------------------------------------------------------------------


def test_record_written_before_hf_runs(fake, models_dir):
    staging = models_dir / f".installing-{NAME}"
    seen: dict = {}

    def on_event(event: dict) -> None:
        if event["event"] == "plan":
            seen["record"] = json.loads((staging / INSTALL_RECORD).read_text())
            seen["hf_runs"] = len(fake.runs())

    code, events = run_install(fake, models_dir, Events(on_event))
    assert code == 0, events
    assert seen["hf_runs"] == 0
    written = seen["record"]
    assert (written["status"], written["pid"]) == ("installing", os.getpid())
    assert (written["repo"], written["sha"]) == (REPO, SHA)
    assert (written["kind"], written["base"], written["include"], written["exclude"]) == ("chat", "llama", [], [])
    assert written["files"] == fake.planned and written["finished"] is None
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", written["started"])
    # hf found the record and the lock (with this helper's pid) already there.
    start = fake.runs()[0]
    assert json.loads(start["record"])["status"] == "installing"
    assert start["lock"] == f"{os.getpid()}\n"
    final = models_dir / NAME
    assert events[0] == {
        "event": "plan", "repo": REPO, "sha": SHA, "name": NAME, "path": str(final), "staging": str(staging),
        "files": [{"path": p, "size": s} for p, s in sorted(fake.planned.items())], "total_bytes": fake.total,
        "missing_bytes": fake.total,
        "command": f"hf download {REPO} --revision {SHA} --exclude '*.py' --local-dir '{final}'",
    }  # fmt: skip


def test_progress_then_installed_and_renamed(fake, models_dir, monkeypatch):
    monkeypatch.setattr(hub_install, "PROGRESS_SECONDS", PROGRESS_SECONDS)
    fake.set_plan(**STEADY)
    code, events = run_install(fake, models_dir)
    assert code == 0, events
    kinds = [e["event"] for e in events]
    assert kinds[0] == "plan" and kinds[-1] == "installed" and set(kinds[1:-1]) == {"progress"}
    progress = events.of("progress")
    done = [p["done"] for p in progress]
    assert len(progress) >= 3 and done == sorted(done)
    assert progress[0]["done"] == 0 and progress[-1]["done"] == fake.total
    assert all(p["total"] == fake.total and isinstance(p["bytes_per_s"], float) for p in progress)
    assert max(p["bytes_per_s"] for p in progress) > 0
    times = [t for e, t in zip(events, events.times, strict=True) if e["event"] == "progress"]
    assert all(later - earlier >= 0.24 for earlier, later in zip(times, times[1:]))  # at most every 0.25 s
    final = models_dir / NAME
    assert events[-1] == {"event": "installed", "path": str(final), "name": NAME, "bytes": fake.total}
    assert not (models_dir / f".installing-{NAME}").exists()
    assert sorted(os.listdir(models_dir)) == [NAME]
    finished = json.loads((final / INSTALL_RECORD).read_text())
    assert finished["status"] == "complete" and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", finished["finished"])
    assert not (final / hub.INSTALL_LOCK).exists()
    assert {p: (final / p).stat().st_size for p in fake.planned} == fake.planned
    assert (final / "config.json").read_text() == (fake.source / "config.json").read_text()
    info = catalog.inspect_folder(final)
    assert (info.kind, info.complete, info.problem) == ("chat", True, None)
    # The scan lists it as Qwartz's own.
    listed = hub.scan(models_dir)["installed"]
    assert [(e["name"], e["installed_by_qwartz"], e["repo"], e["usable"]) for e in listed] == [(NAME, True, REPO, True)]


def test_a_relative_models_dir_is_made_absolute(fake, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # hf runs in "/", so a relative --local-dir would land elsewhere
    code, events = run_install(fake, Path("models"))
    assert code == 0, events
    assert events[-1]["path"] == str(tmp_path / "models" / NAME)
    assert fake.runs()[0]["argv"][-3] == str(tmp_path / "models" / f".installing-{NAME}")


def test_py_files_excluded(fake, models_dir):
    code, _ = run_install(fake, models_dir)
    assert code == 0
    staging = models_dir / f".installing-{NAME}"
    assert fake.runs()[0]["argv"] == [
        "download", REPO, "--revision", SHA, "--exclude", "*.py", "--local-dir", str(staging), "--format", "json",
    ]  # fmt: skip
    final = models_dir / NAME
    assert not (final / "modeling_tiny.py").exists()
    assert "modeling_tiny.py" not in json.loads((final / INSTALL_RECORD).read_text())["files"]


def test_patterns_reach_hf_and_the_record(fake, models_dir):
    include, exclude = ["*.json", "model-*"], ["tokenizer*"]
    code, events = run_install(fake, models_dir, include=include, exclude=exclude)
    assert code == 0, events
    staging = models_dir / f".installing-{NAME}"
    assert fake.runs()[0]["argv"] == [
        "download", REPO, "--revision", SHA, "--include", "*.json", "--include", "model-*", "--exclude", "tokenizer*",
        "--exclude", "*.py", "--local-dir", str(staging), "--format", "json",
    ]  # fmt: skip
    expected = {p: s for p, s in fake.planned.items() if p.endswith(".json") or p.startswith("model-")}
    del expected["tokenizer.json"]
    plan = events[0]
    assert [f["path"] for f in plan["files"]] == sorted(expected) and plan["total_bytes"] == sum(expected.values())
    assert plan["command"].startswith(
        f"hf download {REPO} --revision {SHA} --include '*.json' --include 'model-*' --exclude 'tokenizer*'"
        " --exclude '*.py' --local-dir"
    )
    written = json.loads((models_dir / NAME / INSTALL_RECORD).read_text())
    assert (written["include"], written["exclude"], written["files"]) == (include, exclude, expected)
    assert sorted(p.name for p in (models_dir / NAME).iterdir() if not p.name.startswith(".")) == sorted(expected)


def test_hf_child_env_has_progress_settings(fake, models_dir, monkeypatch):
    for name in AGENT_VARIABLES:
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # the helper's own setting doesn't reach hf
    code, _ = run_install(fake, models_dir)
    assert code == 0
    env = fake.runs()[0]["env"]
    assert env["values"] == {
        "TQDM_POSITION": "-1", "HF_HUB_DISABLE_PROGRESS_BARS": "0", "HF_HUB_DISABLE_UPDATE_CHECK": "1",
    }  # fmt: skip
    assert not set(AGENT_VARIABLES) & set(env["names"])
    assert {"HF_TOKEN_PATH", "FAKE_HF_PLAN"} <= set(env["names"])  # the rest of the helper's environment


def test_hf_progress_lines():
    parse = hub_install.parse_progress
    # hf 1.33's byte bar (XET_BYTES_BAR_FORMAT, sizes by tqdm's format_sizeof), as it shows on a pipe.
    assert parse("Reconstructing (incomplete total...):  45%|████▌     | 3.87kB / 20.0MB,  1.20MB/s") == 3870
    done = parse("\x1b[AReconstruction complete: 100%|██████████| 5.98GB / 5.98GB,  41.0MB/s")
    assert done == 5_980_000_000
    assert parse("Reconstructing (incomplete total...):   0%|          | 0.00B / 1.00kB") == 0
    assert parse("Downloading (incomplete total...): 1234B / 5000B") == 1234  # the fake's
    assert parse("Fetching 16 files:  50%|█████     | 8/16 [00:01<00:01,  6.00it/s]") is None
    assert parse("Downloading bytes: |██████████| 3.87kB,  1.20MB/s") is None
    assert parse("Downloading bytes: █████     |  305MB, 18.5MB/s  \x1b[A") is None
    assert parse("Error: Access denied. This repository requires approval.") is None


def test_hf_transfer_lines():
    parse = hub_install.parse_transfer
    # hf 1.33's transfer bar (XET_TRANSFER_BAR_FORMAT): bytes from the network this run, unit-scaled, no total.
    assert parse("Downloading bytes: █████     |  305MB, 18.5MB/s  \x1b[A") == 305_000_000
    assert parse("Downloading bytes:           | 16.3kB            ") == 16_300
    assert parse("\x1b[ADownloading bytes: ██████████| 1.23GB, 41.0MB/s  ") == 1_230_000_000
    assert parse("Downloading bytes: ██████████|  586MB, 15.2MB/s  ") == 586_000_000
    assert parse("Downloading bytes:           | 0.00B            ") == 0
    assert parse("Downloading bytes:           |   999B,  1.00kB/s  ") == 999
    # Not the transfer bar: the reconstruction bar (bytes on disk), the fake's own bar, the files bar, an error.
    assert parse("Reconstructing (incomplete total...):  45%|████▍     |  268MB /  600MB, 7.84MB/s  \x1b[A") is None
    assert parse("Reconstruction complete: 100%|██████████| 5.98GB / 5.98GB,  41.0MB/s") is None
    assert parse("Downloading (incomplete total...): 1234B / 5000B") is None
    assert parse("Fetching 16 files:  50%|█████     | 8/16 [00:01<00:01,  6.00it/s]") is None
    assert parse("Error: Access denied. This repository requires approval.") is None
    # hf's stderr as it comes: lines ended by \r or \n, each followed by ESC[A, the two bars interleaved.
    output = hub_install._HfOutput()
    output.read_stderr(io.BytesIO(
        "\rDownloading bytes:           | 16.3kB            \x1b[A"
        "\rDownloading bytes: █████     |  305MB, 18.5MB/s  \x1b[A"
        "\nReconstructing (incomplete total...):  45%|████▍     |  268MB /  600MB, 7.84MB/s  \x1b[A"
        "\rDownloading bytes: ██████    |  312MB, 18.4MB/s  \x1b[A".encode()
    ))  # fmt: skip
    assert (output.transferred, output.reconstructed) == (312_000_000, 268_000_000)
    assert (output.last_line, output.last_error) == (None, None)
    assert hub_install._HfOutput().transferred is None  # no transfer bar seen yet


@pytest.mark.parametrize("resume", [False, True], ids=["fresh", "resume"])
def test_progress_follows_transfer_bytes_between_disk_flushes(fake, models_dir, monkeypatch, resume):
    """The bytes on disk and the reconstruction bar move only when a shard is flushed whole, about 1.5 s apart; the
    transfer bar moves every 0.05 s, and `done` follows it, added to what was already in place."""
    monkeypatch.setattr(hub_install, "PROGRESS_SECONDS", PROGRESS_SECONDS)
    already = 0
    if resume:  # the first shard finished before a pause
        staging = paused_folder(models_dir, fake)
        (staging / SHARDS[0]).write_bytes(b"w" * SHARD_BYTES)
        already = SHARD_BYTES
    fake.set_plan(**XET)
    code, events = run_install(fake, models_dir)
    assert code == 0 and events[-1]["event"] == "installed", events
    assert events[0]["missing_bytes"] == fake.total - already
    timed = [(t, e) for e, t in zip(events, events.times, strict=True) if e["event"] == "progress"]
    done = [e["done"] for _, e in timed]
    assert done[0] == already and done[-1] == fake.total
    assert done == sorted(done) and all(d <= fake.total for d in done)
    # Once it starts moving, `done` moves at least every second until the last byte.
    changes = [t for (t, e), (_, before) in zip(timed[1:], timed) if e["done"] > before["done"]]
    gaps = [round(later - earlier, 2) for earlier, later in zip(changes, changes[1:])]
    assert len(changes) >= 5 and max(gaps) <= 1.0, (gaps, done)
    # bytes_per_s is the network's rate, not the disk's: it doesn't sink while a shard is still in memory.
    settled = [e["bytes_per_s"] for t, e in timed if changes[0] + 1.0 <= t <= changes[-1]]
    assert settled and min(settled) >= 0.4 * XET_RATE and max(settled) <= 1.2 * XET_RATE, settled


def test_rate_follows_the_transfer_bar(tmp_path, monkeypatch):
    """`bytes_per_s` is the transfer bar's rate over 5 s, steady while xet's flushes make the disk jump; with nothing
    arriving, the heartbeat keeps coming every second and the rate falls to 0."""
    monkeypatch.setattr(hub_install, "PROGRESS_SECONDS", PROGRESS_SECONDS)
    mb = 1_000_000
    clock = {"now": 1000.0}
    disk = {"bytes": 0}
    monkeypatch.setattr(hub_install, "disk_bytes", lambda staging, planned: disk["bytes"])
    total = 200 * mb
    events = Events()
    progress = hub_install._Progress(
        events, tmp_path, {"model.safetensors": total}, total, 0, clock=lambda: clock["now"]
    )
    progress.tick(0, None, force=True)
    received = written = 0
    for step in range(1, 81):  # 8 s at 10 MB/s, a transfer line every 0.1 s
        clock["now"] += 0.1
        received += mb
        if step % 30 == 0:  # a flush: the disk and the reconstruction bar jump, a little ahead (xet compresses)
            written = disk["bytes"] = int(received * 1.02)
        progress.tick(written, received)
    progress.tick(written, received, force=True)  # the last of it
    moving = events.of("progress")[1:]
    assert len(moving) >= 25
    assert all(later["done"] > earlier["done"] for earlier, later in zip(moving, moving[1:]))
    assert all(abs(e["bytes_per_s"] - 10 * mb) < 1000 for e in moving), [e["bytes_per_s"] for e in moving]
    lead = int(60 * mb * 1.02) - 60 * mb  # the most the disk was ahead of the transfer bar: the second flush
    assert moving[-1]["done"] == 80 * mb + lead  # the transfer bar's count, plus that
    stalled_from = len(events)
    for _ in range(70):  # 7 s with nothing new
        clock["now"] += 0.1
        progress.tick(written, received)
    stalled = events[stalled_from:]
    assert 6 <= len(stalled) <= 7 and all(e["done"] == 80 * mb + lead for e in stalled)
    rates = [e["bytes_per_s"] for e in stalled]
    assert rates == sorted(rates, reverse=True) and rates[-1] == 0.0, rates


@pytest.mark.parametrize("ratio", [0.977, 0.9])
def test_progress_keeps_moving_while_xet_compresses(tmp_path, monkeypatch, ratio):
    """xet compresses, so the transfer bar falls behind the true bytes by (1 - ratio) of every byte fetched, a gap
    that grows for the whole run (586 MB for a 600 MB file, RECON §17). Every flush brings the disk up to the true
    count. `done` must not then wait for the transfer bar to make up the whole gap, nor claim bytes not yet received,
    and `bytes_per_s` stays the network's rate."""
    monkeypatch.setattr(hub_install, "PROGRESS_SECONDS", PROGRESS_SECONDS)
    mb = 1_000_000
    clock = {"now": 1000.0}
    disk = {"bytes": 0}
    monkeypatch.setattr(hub_install, "disk_bytes", lambda staging, planned: disk["bytes"])
    sizes = (1500 * mb, 1500 * mb)  # two shards, one after the other
    rate = 15 * mb  # on the network, a second
    truth = {"bytes": 0.0}  # the files' bytes received so far
    sent: list[tuple[float, int, float, float]] = []  # (time, done, bytes_per_s, truth) of each event

    def emit(event: str, **fields) -> None:
        sent.append((clock["now"], fields["done"], fields["bytes_per_s"], truth["bytes"]))

    progress = hub_install._Progress(emit, tmp_path, {}, sum(sizes), 0, clock=lambda: clock["now"])
    progress.tick(0, None, force=True)
    transferred = 0.0
    finished = 0
    for size in sizes:
        received = flushed = 0.0
        while received < size:  # a transfer line every 0.1 s, a flush every 300 MB
            clock["now"] += 0.1
            transferred += rate * 0.1
            received = min(size, received + rate * 0.1 / ratio)
            truth["bytes"] = finished + received
            if received - flushed >= 300 * mb or received == size:
                flushed = received
                disk["bytes"] = finished + int(flushed)
            progress.tick(disk["bytes"], int(transferred))
        finished += size
    changes = [t for (t, done, _, _), (_, before, _, _) in zip(sent[1:], sent) if done > before]
    gaps = [round(later - earlier, 2) for earlier, later in zip(changes, changes[1:])]
    assert len(changes) > 100 and max(gaps) <= 1.0, max(gaps)
    assert all(done <= true for _, done, _, true in sent)
    assert sent[-1][1] == sum(sizes)
    settled = [bytes_per_s for t, _, bytes_per_s, _ in sent if t >= 1000.0 + hub_install.RATE_WINDOW_SECONDS]
    assert settled and all(abs(r - rate) < 0.01 * rate for r in settled), (min(settled), max(settled))


def test_a_restarted_http_download_is_not_counted_twice(tmp_path, monkeypatch):
    """A server that answers a Range retry with 200 makes huggingface_hub truncate the file and take the bytes back
    from both bars (`file_download.py:404-416`). The disk falls with the transfer bar, while `_HfOutput` keeps the
    reconstruction bar's highest count. `done` waits for the new attempt to pass the old one and never runs ahead of
    it."""
    monkeypatch.setattr(hub_install, "PROGRESS_SECONDS", PROGRESS_SECONDS)
    mb = 1_000_000
    clock = {"now": 1000.0}
    disk = {"bytes": 0}
    monkeypatch.setattr(hub_install, "disk_bytes", lambda staging, planned: disk["bytes"])
    events = Events()
    progress = hub_install._Progress(events, tmp_path, {}, 100 * mb, 0, clock=lambda: clock["now"])
    progress.tick(0, None, force=True)
    written = 0
    for received in [*range(0, 61 * mb, 3 * mb), *range(0, 101 * mb, 3 * mb)]:  # 60 MB, then from the start
        clock["now"] += 0.3
        disk["bytes"] = received  # HTTP writes as it receives
        written = max(written, received)
        progress.tick(written, received)
        assert progress.done == max(written, received), (received, progress.done)


@pytest.mark.parametrize("ratio", [0.9, 1.25])
def test_last_progress_is_the_total(fake, models_dir, ratio):
    """xet compresses, so the transfer bar can end below the files' sizes (or above, with retries); `done` never
    passes `total`, and the last progress before `installed` is `done == total`."""
    fake.set_plan(**{**XET, "chunk": 8192, "delay": 0.01, "transfer_ratio": ratio, "flush": 20_000})
    code, events = run_install(fake, models_dir)
    assert code == 0 and events[-1]["event"] == "installed", events
    last = events[-2]
    assert (last["event"], last["done"], last["total"]) == ("progress", fake.total, fake.total)
    done = [p["done"] for p in events.of("progress")]
    assert done == sorted(done) and all(d <= fake.total for d in done)


# Pausing: SIGTERM and stdin --------------------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["group", "helper"])
def test_sigterm_pauses_and_resume_fetches_only_missing(fake, models_dir, helpers, target):
    fake.set_plan(**SLOW)
    helper = helpers()
    wait_until(lambda: SHARDS[0] in fake.wrote(), helper)
    if target == "group":  # what the app does: the helper and hf get it together
        os.killpg(helper.pid, signal.SIGTERM)
    else:  # the helper alone stops hf
        os.kill(helper.pid, signal.SIGTERM)
    events = finish(helper)
    assert helper.returncode == 0, helper.log.read_text()
    first = fake.wrote()
    assert SHARDS[1] not in first  # it stopped midway
    staging = models_dir / f".installing-{NAME}"
    assert events[0]["event"] == "plan" and events[-1] == {
        "event": "paused", "done": sum(fake.planned[p] for p in first), "total": fake.total,
    }  # fmt: skip
    assert {e["event"] for e in events[1:-1]} <= {"progress"}
    assert "terminated" in [e["event"] for e in fake.log()]
    assert incomplete_files(staging) == []
    assert not catalog.lock_held(staging / hub.INSTALL_LOCK)
    assert (staging / hub.INSTALL_LOCK).read_text() == ""  # emptied while still held: no stale pid to signal
    assert json.loads((staging / INSTALL_RECORD).read_text())["status"] == "installing"
    assert not (models_dir / NAME).exists()
    # Resume: only what is missing is fetched.
    fake.set_plan(**FAST)
    code, events = run_install(fake, models_dir)
    assert code == 0 and events[-1]["event"] == "installed", events
    assert events[0]["missing_bytes"] == fake.total - sum(fake.planned[p] for p in first)
    second = fake.runs()[-1]["pid"]
    assert set(first).isdisjoint(fake.wrote(second)) and set(first) | set(fake.wrote(second)) == set(fake.planned)
    assert {e["path"] for e in fake.log() if e["event"] == "skipped" and e["pid"] == second} == set(first)
    assert catalog.inspect_folder(models_dir / NAME).complete


def test_stdin_eof_pauses(fake, models_dir, helpers):
    fake.set_plan(**SLOW)
    helper = helpers(stdin=subprocess.PIPE)
    wait_until(lambda: SHARDS[0] in fake.wrote(), helper)
    hf_pid = fake.runs()[0]["pid"]
    helper.stdin.close()  # what happens when the app quits or dies
    events = finish(helper)
    assert helper.returncode == 0, helper.log.read_text()
    assert events[-1]["event"] == "paused"
    with pytest.raises(ProcessLookupError):
        os.kill(hf_pid, 0)
    assert [e["pid"] for e in fake.log() if e["event"] == "terminated"] == [hf_pid]
    assert incomplete_files(models_dir / f".installing-{NAME}") == []


@pytest.mark.parametrize("stdin", ["devnull", "file"])
def test_stdin_that_is_not_a_pipe_is_not_watched(fake, models_dir, helpers, tmp_path, stdin):
    if stdin == "devnull":
        helper = helpers(stdin=subprocess.DEVNULL)
    else:
        (tmp_path / "empty").write_bytes(b"")
        with open(tmp_path / "empty", "rb") as empty:  # EOF at once, if it were watched
            helper = helpers(stdin=empty)
    events = finish(helper)
    assert helper.returncode == 0, helper.log.read_text()
    assert events[-1]["event"] == "installed"


def test_stdin_eof_in_process_pauses(fake, models_dir):
    fake.set_plan(**SLOW)
    read_end, write_end = os.pipe()

    def on_event(event: dict) -> None:
        if event["event"] == "progress" and event["done"] > 0 and write_end not in closed:
            os.close(write_end)
            closed.append(write_end)

    closed: list[int] = []
    with os.fdopen(read_end, "rb") as stdin:
        code, events = run_install(fake, models_dir, Events(on_event), stdin=stdin)
    assert code == 0 and events[-1]["event"] == "paused", events
    assert not alive(fake.runs()[0]["pid"])


def test_a_pause_as_hf_exits_0_lets_the_install_complete(fake, models_dir):
    def on_event(event: dict) -> None:
        # The first progress comes as hf starts; the pause is asked for once hf has exited 0 but before the
        # helper has looked at it again.
        if event["event"] == "progress" and not asked:
            wait_until(lambda: fake.runs())
            hf_pid = fake.runs()[0]["pid"]
            exited = os.waitid(os.P_PID, hf_pid, os.WEXITED | os.WNOWAIT)  # exited, not yet reaped
            assert (exited.si_code, exited.si_status) == (os.CLD_EXITED, 0)
            asked.append(hf_pid)
            os.kill(os.getpid(), signal.SIGTERM)  # the in-process run's handler asks for a pause

    asked: list[int] = []
    code, events = run_install(fake, models_dir, Events(on_event))
    assert asked and code == 0, events
    assert events[-1] == {"event": "installed", "path": str(models_dir / NAME), "name": NAME, "bytes": fake.total}
    assert not (models_dir / f".installing-{NAME}").exists()


# Resume and the install lock ------------------------------------------------------------------------------------


def test_resume_keeps_the_paused_installs_patterns(fake, models_dir):
    expected = patterned(fake)

    def pause_at_plan(event: dict) -> None:
        if event["event"] == "plan":
            os.kill(os.getpid(), signal.SIGTERM)  # the in-process run's handler asks for a pause

    code, events = run_install(fake, models_dir, Events(pause_at_plan), include=INCLUDE, exclude=EXCLUDE)
    assert code == 0 and events[-1] == {"event": "paused", "done": 0, "total": sum(expected.values())}, events
    assert fake.runs() == []
    # Resume as the app does: the repo, sha and name from scan's Paused, and no patterns.
    [paused] = hub.scan(models_dir)["paused"]
    events = Events()
    code = hub_install.install(
        hub.FixtureBackend(fake.root), paused["repo"], paused["sha"], models_dir, name=paused["name"], emit=events,
        stdin=None,
    )  # fmt: skip
    assert code == 0 and events[-1]["event"] == "installed", events
    plan = events[0]
    assert [f["path"] for f in plan["files"]] == sorted(expected) and plan["total_bytes"] == sum(expected.values())
    assert "--include '*.json' --include 'model-*' --exclude 'tokenizer*'" in plan["command"]
    assert fake.runs()[0]["argv"][4:10] == ["--include", "*.json", "--include", "model-*", "--exclude", "tokenizer*"]
    final = models_dir / NAME
    assert sorted(p.name for p in final.iterdir() if not p.name.startswith(".")) == sorted(expected)
    written = json.loads((final / INSTALL_RECORD).read_text())
    assert (written["include"], written["exclude"], written["files"]) == (INCLUDE, EXCLUDE, expected)


def test_resume_with_other_patterns_is_refused(fake, models_dir):
    staging = paused_folder(models_dir, fake, include=INCLUDE, exclude=EXCLUDE)
    message = (
        f"The install paused in .installing-{NAME} was started with other --include or --exclude patterns; "
        "resume it without patterns, or discard it first."
    )
    for change in ({"include": [*INCLUDE, "*.txt"]}, {"include": INCLUDE}, {"exclude": EXCLUDE}, {"exclude": ["x"]}):
        code, events = run_install(fake, models_dir, **change)
        assert (code, events) == (1, [{"event": "error", "code": "bad_request", "message": message}]), change
    assert fake.runs() == [] and not (staging / hub.INSTALL_LOCK).exists()
    # The record's patterns, in another order, resume it.
    code, events = run_install(fake, models_dir, include=INCLUDE[::-1], exclude=EXCLUDE)
    assert code == 0 and events[-1]["event"] == "installed", events
    assert [f["path"] for f in events[0]["files"]] == sorted(patterned(fake))


def test_resume_stops_a_live_helper_first(fake, models_dir):
    staging = paused_folder(models_dir, fake)
    lock = staging / hub.INSTALL_LOCK
    stand_in = subprocess.Popen(
        [sys.executable, "-c", STAND_IN, str(lock)], process_group=0, stdout=subprocess.PIPE, text=True
    )
    died: dict[str, float] = {}
    reaped = threading.Event()

    def reap() -> None:
        stand_in.wait()
        died["at"] = time.time()
        reaped.set()

    try:
        assert stand_in.stdout.readline().strip() == "locked"
        threading.Thread(target=reap, daemon=True).start()
        assert catalog.lock_held(lock)
        code, events = run_install(fake, models_dir)
        assert code == 0 and events[-1]["event"] == "installed", events
        assert reaped.wait(5)
        assert stand_in.returncode == -signal.SIGTERM
        start = fake.runs()[0]
        assert died["at"] < start["time"]  # stopped before the new hf started
        assert start["lock"] == f"{os.getpid()}\n"
    finally:
        if stand_in.poll() is None:
            stand_in.kill()
        stand_in.stdout.close()


def test_resume_never_signals_an_unrelated_pid(fake, models_dir):
    sleeper = subprocess.Popen(["sleep", "60"], process_group=0)
    try:
        staging = paused_folder(models_dir, fake, pid=sleeper.pid)
        (staging / hub.INSTALL_LOCK).write_text(f"{sleeper.pid}\n")  # a stale pid, now someone else's
        code, events = run_install(fake, models_dir)
        assert code == 0 and events[-1]["event"] == "installed", events
        assert sleeper.poll() is None
    finally:
        sleeper.kill()
        sleeper.wait()


def test_a_brief_shared_lock_never_gets_a_stale_pid_signalled(fake, models_dir, monkeypatch):
    """A scan's probe (a shared flock for an instant) at the moment Resume looks makes the lock look held; the
    stale pid in the file must not be signalled for it."""
    monkeypatch.setattr(hub_install, "LOCK_RETRY_SECONDS", 2.0, raising=False)  # room for a slow machine
    sleeper = subprocess.Popen(["sleep", "60"], process_group=0)  # an unrelated app, leading its own group
    staging = paused_folder(models_dir, fake, pid=sleeper.pid)
    lock = staging / hub.INSTALL_LOCK
    lock.write_text(f"{sleeper.pid}\n")  # a stale pid, now someone else's
    probe = subprocess.Popen(
        [sys.executable, "-c",
         "import fcntl, os, sys\n"
         "fd = os.open(sys.argv[1], os.O_RDONLY)\n"
         "fcntl.flock(fd, fcntl.LOCK_SH)\n"
         "print('locked', flush=True)\n"
         "sys.stdin.read()\n",
         str(lock)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    real_try_lock = hub_install._try_lock

    def try_lock(fd: int) -> bool:
        taken = real_try_lock(fd)
        if not taken and not probe.stdin.closed:
            probe.stdin.close()  # the probe ends an instant after Resume first finds the lock held
        return taken

    monkeypatch.setattr(hub_install, "_try_lock", try_lock)
    try:
        assert probe.stdout.readline().strip() == "locked"
        code, events = run_install(fake, models_dir)
        assert code == 0 and events[-1]["event"] == "installed", events
        assert probe.stdin.closed  # the lock was found held
        assert sleeper.poll() is None
    finally:
        for proc in (sleeper, probe):
            if proc.poll() is None:
                proc.kill()
            proc.wait(5)
        probe.stdout.close()


def test_lock_outlives_a_killed_helper(fake, models_dir, helpers):
    fake.set_plan(**SLOW)
    helper = helpers()
    staging = models_dir / f".installing-{NAME}"
    lock = staging / hub.INSTALL_LOCK
    try:
        wait_until(lambda: "config.json" in fake.wrote(), helper)
        orphan = fake.runs()[0]
        assert orphan["pgid"] == helper.pid  # hf runs in the helper's process group
        os.kill(helper.pid, signal.SIGKILL)  # the helper alone, not its group
        helper.wait(5)
        assert alive(orphan["pid"])
        assert catalog.lock_held(lock)  # hf inherited it
        assert lock.read_text() == f"{helper.pid}\n"
        fake.set_plan(**FAST)
        code, events = run_install(fake, models_dir)
        assert code == 0 and events[-1]["event"] == "installed", events
        assert [e["pid"] for e in fake.log() if e["event"] == "terminated"] == [orphan["pid"]]
        wait_until(lambda: not alive(orphan["pid"]), timeout=5)
        final = models_dir / NAME
        assert catalog.inspect_folder(final).complete
        assert incomplete_files(final) == [] and not (final / hub.INSTALL_LOCK).exists()
    finally:
        try:
            os.killpg(helper.pid, signal.SIGKILL)  # an orphaned hf, if the test failed early
        except (ProcessLookupError, PermissionError):
            pass


def test_leftover_incomplete_is_swept(fake, models_dir):
    staging = paused_folder(models_dir, fake)
    download = staging / ".cache" / "huggingface" / "download"
    (download / "sub").mkdir(parents=True)
    (download / "x.safetensors.deadbeef.incomplete").write_bytes(b"x" * 500_000)  # bigger than the repo
    (download / "sub" / "y.json.0badc0de.incomplete").write_bytes(b"y" * 10)
    (staging / hub.INSTALL_LOCK).write_text("")
    code, events = run_install(fake, models_dir)
    assert code == 0 and events[-1]["event"] == "installed", events
    assert fake.runs()[0]["incomplete"] == []  # swept before hf started
    progress = events.of("progress")
    assert progress[0]["done"] == 0 and all(p["done"] <= p["total"] for p in progress)
    final = models_dir / NAME
    assert incomplete_files(final) == [] and not (final / hub.INSTALL_LOCK).exists()
    assert catalog.inspect_folder(final).complete is True


@pytest.mark.parametrize("content", ["own pid", "own group", "pid 1", "empty"])
def test_a_live_attempt_that_cant_be_stopped_is_internal(fake, models_dir, monkeypatch, content):
    monkeypatch.setattr(hub_install, "PID_WAIT_SECONDS", 0.1)
    monkeypatch.setattr(hub_install, "STOP_TERM_SECONDS", 0.1)
    monkeypatch.setattr(hub_install, "STOP_KILL_SECONDS", 0.1)
    staging = paused_folder(models_dir, fake)
    lock = staging / hub.INSTALL_LOCK
    pid = {"own pid": f"{os.getpid()}\n", "own group": f"{os.getpgrp()}\n", "pid 1": "1\n", "empty": ""}[content]
    lock.write_text(pid)
    with flock_held_by_another_process(lock, "LOCK_EX"):  # alive, and never signalled: its pid isn't in the file
        code, events = run_install(fake, models_dir)
    assert code == 1
    assert events == [
        {"event": "error", "code": "internal",
         "message": f"An earlier install of {NAME} is still running and couldn't be stopped."},
    ]  # fmt: skip
    assert fake.runs() == []


# Refusals ----------------------------------------------------------------------------------------------------------


def test_disk_full_refuses_before_starting(fake, models_dir, monkeypatch):
    free = {"bytes": fake.total + 2 * GIB - 1}
    monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(10**13, 0, free["bytes"]))
    code, events = run_install(fake, models_dir)
    assert code == 1
    assert [(e["event"], e["code"]) for e in events] == [("error", "disk_full")]
    assert "disk space" in events[0]["message"]
    assert fake.runs() == [] and list(models_dir.iterdir()) == []
    # The missing bytes plus 2 GiB are enough.
    free["bytes"] += 1
    code, events = run_install(fake, models_dir)
    assert code == 0 and events[-1]["event"] == "installed", events


def test_disk_check_on_resume_counts_only_missing_bytes(fake, models_dir, monkeypatch):
    staging = paused_folder(models_dir, fake)
    (staging / SHARDS[0]).write_bytes(b"w" * SHARD_BYTES)  # finished before the pause
    missing = fake.total - SHARD_BYTES
    free = {"bytes": missing + 2 * GIB - 1}
    monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(10**13, 0, free["bytes"]))
    code, events = run_install(fake, models_dir)
    assert (code, events[-1]["code"]) == (1, "disk_full")
    assert fake.runs() == [] and not catalog.lock_held(staging / hub.INSTALL_LOCK)
    free["bytes"] += 1
    code, events = run_install(fake, models_dir)
    assert code == 0 and events[0]["missing_bytes"] == missing and events[-1]["event"] == "installed", events


def test_collision_names_by_author(fake, models_dir):
    taken = models_dir / NAME
    taken.mkdir()
    (taken / INSTALL_RECORD).write_text(record("someone/else", "1" * 40, status="complete"))
    code, events = run_install(fake, models_dir)
    assert code == 0, events
    other = f"{NAME}--qwartz-test"
    assert (events[0]["name"], events[-1]["path"]) == (other, str(models_dir / other))
    assert events[0]["command"].endswith(f"--local-dir '{models_dir / other}'")
    assert json.loads((taken / INSTALL_RECORD).read_text())["repo"] == "someone/else"  # untouched
    assert sorted(os.listdir(models_dir)) == [NAME, other]


def test_already_installed_errors(fake, models_dir):
    final = models_dir / NAME
    final.mkdir()
    (final / INSTALL_RECORD).write_text(record(status="complete"))
    code, events = run_install(fake, models_dir)
    assert code == 1
    assert [(e["event"], e["code"]) for e in events] == [("error", "already_installed")]
    assert NAME in events[0]["message"]
    assert fake.runs() == [] and sorted(os.listdir(models_dir)) == [NAME]


@pytest.mark.parametrize("held_by", ["another repo", "no record", "an unreadable record"])
def test_a_paused_install_of_another_repo_gets_the_author_suffix(fake, models_dir, held_by):
    # The name is taken, as by a final folder of another repo: the install goes to <name>--<author> (spec,
    # Installer) and never touches the paused one.
    staging = paused_folder(models_dir, fake, repo="someone/else")
    if held_by == "no record":
        (staging / INSTALL_RECORD).unlink()
    elif held_by == "an unreadable record":
        (staging / INSTALL_RECORD).write_text("{not json")
    kept = sorted(p.name for p in staging.iterdir())
    other = f"{NAME}--qwartz-test"
    code, events = run_install(fake, models_dir, name=NAME)
    assert code == 0, events
    assert events[0]["name"] == other
    assert events[0]["command"].endswith(f"--local-dir '{models_dir / other}'")
    assert events[-1] == {"event": "installed", "path": str(models_dir / other), "name": other, "bytes": fake.total}
    assert sorted(p.name for p in staging.iterdir()) == kept  # untouched
    if held_by == "another repo":
        assert json.loads((staging / INSTALL_RECORD).read_text())["repo"] == "someone/else"
    assert not (models_dir / NAME).exists()
    assert sorted(os.listdir(models_dir)) == [f".installing-{NAME}", other]


def test_resume_after_the_repo_was_renamed_on_the_hub_resumes_the_paused_folder(fake, models_dir):
    # The app resumes with the id the record holds; the Hub redirects it to the repo's new id. The paused folder is
    # still this install's, so it resumes there (no second download into <name>--<new author>), and the record
    # takes the Hub's new spelling.
    old = "old-owner/tiny-chat-4bit"

    class Renamed(hub.FixtureBackend):
        def model_info(self, repo, revision):
            return super().model_info(REPO if repo.casefold() == old.casefold() else repo, revision)

    staging = paused_folder(models_dir, fake, repo=old)
    events = Events()
    code = hub_install.install(Renamed(fake.root), old, SHA, models_dir, name=NAME, emit=events, stdin=None)
    assert code == 0, events
    assert events[0]["name"] == NAME and events[0]["repo"] == REPO
    assert events[-1] == {"event": "installed", "path": str(models_dir / NAME), "name": NAME, "bytes": fake.total}
    assert not staging.exists()
    assert json.loads((models_dir / NAME / INSTALL_RECORD).read_text())["repo"] == REPO
    assert sorted(os.listdir(models_dir)) == [NAME]


def test_a_paused_install_of_this_repo_at_another_commit_is_refused(fake, models_dir):
    staging = paused_folder(models_dir, fake, sha="f" * 40)
    message = f"Another install is paused in .installing-{NAME}; resume or discard it first."
    code, events = run_install(fake, models_dir)
    assert (code, events) == (1, [{"event": "error", "code": "bad_request", "message": message}])
    unreadable = {**json.loads(record()), "include": "*.json"}  # this repo, with patterns Qwartz can't read back
    (staging / INSTALL_RECORD).write_text(json.dumps(unreadable))
    assert run_install(fake, models_dir)[1] == [{"event": "error", "code": "bad_request", "message": message}]
    assert fake.runs() == [] and not (staging / hub.INSTALL_LOCK).exists()
    assert sorted(os.listdir(models_dir)) == [f".installing-{NAME}"]


@pytest.mark.parametrize(
    ("fail", "code", "says"),
    [
        ("gated", "gated", "requires approval"),
        ("not_found", "not_found", "Repository not found."),
        ("midway", "download_failed", "Connection reset by peer."),
        ("local_entry", "download_failed", "Local entry not found."),
    ],
)
def test_hf_errors_pass_through_and_keep_staging(fake, models_dir, fail, code, says):
    fake.set_plan(fail=fail, **FAST)
    status, events = run_install(fake, models_dir)
    assert status == 1
    error = events[-1]
    assert (error["event"], error["code"]) == ("error", code)
    assert says in error["message"]
    if fail == "gated":
        assert error["message"].startswith("Access denied. This repository requires approval.")
        assert f"https://huggingface.co/{REPO}" in error["message"]
    staging = models_dir / f".installing-{NAME}"
    assert json.loads((staging / INSTALL_RECORD).read_text())["status"] == "installing"  # kept for Resume
    assert incomplete_files(staging) == [] and not catalog.lock_held(staging / hub.INSTALL_LOCK)
    assert (staging / hub.INSTALL_LOCK).read_text() == ""
    assert not (models_dir / NAME).exists()
    fake.set_plan(**FAST)
    status, events = run_install(fake, models_dir)
    assert status == 0 and events[-1]["event"] == "installed", events


def test_a_dropped_connection_is_download_failed_with_the_resume_hint(fake, models_dir):
    # hf 1.33 prints "Local entry not found. <cause>" when a file's check fails from a connection error, a timeout
    # or a Hub 5xx (file_download.py:1959-1965): the repo is there, so Resume can finish the install.
    fake.set_plan(fail="local_entry", **FAST)
    status, events = run_install(fake, models_dir)
    assert (status, events[-1]["event"], events[-1]["code"]) == (1, "error", "download_failed")
    message = events[-1]["message"]
    assert "Local entry not found. [Errno 8] nodename nor servname provided, or not known" in message
    assert message.endswith("Resume to try again; finished files are kept.")
    staging = models_dir / f".installing-{NAME}"
    assert json.loads((staging / INSTALL_RECORD).read_text())["status"] == "installing"
    fake.set_plan(**FAST)
    status, events = run_install(fake, models_dir)
    assert status == 0 and events[-1]["event"] == "installed", events


HF_HINT = "Hint: set HF_DEBUG=1 as environment variable for full traceback."


@pytest.mark.parametrize(
    ("lines", "code"),
    [
        # hf 1.33's own lines (huggingface_hub cli/_errors.py:39-105), as `Error: ` plus the formatted exception.
        (["Repository 'qwartz-test/tiny-chat-4bit' not found.", "If the repo is private, make sure you are "
          "authenticated and your token has the required permissions."], "not_found"),
        (["Repository not found."], "not_found"),
        (["Model 'qwartz-test/tiny-chat-4bit' not found."], "not_found"),
        (["Revision not found in repository 'qwartz-test/tiny-chat-4bit'."], "not_found"),
        (["Revision not found in repository. Check the revision parameter."], "not_found"),
        (["File not found in repository 'qwartz-test/tiny-chat-4bit'.", "URL: https://huggingface.co/x/y"],
         "not_found"),
        (["Access denied. Repository 'qwartz-test/tiny-chat-4bit' requires approval."], "gated"),
        (["Local entry not found. [Errno 8] nodename nor servname provided, or not known"], "download_failed"),
        (["Local entry not found. The read operation timed out"], "download_failed"),
        (["Local entry not found. 503 Server Error: Service Unavailable for url: https://huggingface.co/x"],
         "download_failed"),
        (["Something else went wrong, and a word like not found appears in it."], "download_failed"),
    ],
)  # fmt: skip
def test_which_hf_error_lines_are_not_found(lines, code):
    run = hub_install._Install(
        backend=None, repo=REPO, sha=SHA, models_dir=Path("/nonexistent"), name=None, include=(), exclude=(),
        emit=Events(), hf_command=None, stdin=None,
    )  # fmt: skip
    run.hf_output = hub_install._HfOutput()
    run.hf_output.read_stderr(io.BytesIO(("\n".join([f"Error: {lines[0]}", *lines[1:], HF_HINT]) + "\n").encode()))
    error = run._hf_failure(1, REPO)
    assert error.code == code
    assert lines[0] in error.message
    if code == "download_failed":
        assert error.message.endswith("Resume to try again; finished files are kept.")


def test_gated_error_passes_through(fake, models_dir):
    fake.set_plan(fail="gated")
    code, events = run_install(fake, models_dir)
    assert code == 1
    assert events[-1]["code"] == "gated" and "requires approval" in events[-1]["message"]


def test_hf_that_finishes_with_files_missing_is_download_failed(fake, models_dir):
    info_path = fake.root / REPO.replace("/", "--") / "info.json"
    info = json.loads(info_path.read_text())
    for sibling in info["siblings"]:
        if sibling["rfilename"] == SHARDS[1]:
            sibling["size"] = SHARD_BYTES + 1  # the tree says one byte more than hf writes, and hf exits 0
    info_path.write_text(json.dumps(info))
    code, events = run_install(fake, models_dir)
    assert (code, events[-1]["code"]) == (1, "download_failed")
    assert SHARDS[1] in events[-1]["message"]
    assert (models_dir / f".installing-{NAME}").is_dir() and not (models_dir / NAME).exists()


INSTALL_REFUSALS = [
    ({"sha": "main"}, "bad_request"),
    ({"sha": SHA[:12]}, "bad_request"),
    ({"sha": SHA.upper()}, "bad_request"),
    ({"repo": "not a repo"}, "bad_request"),
    ({"name": ".hidden"}, "bad_request"),
    ({"name": "a/b"}, "bad_request"),
    ({"name": ""}, "bad_request"),
    ({"include": ["-x"]}, "bad_request"),
    ({"exclude": [""]}, "bad_request"),
    ({"repo": "nobody/nothing-here"}, "not_found"),
    ({"sha": "f" * 40}, "not_found"),
]


@pytest.mark.parametrize(("change", "code"), INSTALL_REFUSALS)
def test_install_refuses_bad_arguments(fake, models_dir, change, code):
    arguments = {"repo": REPO, "sha": SHA, **change}
    events = Events()
    options = {k: v for k, v in arguments.items() if k not in ("repo", "sha")}
    status = hub_install.install(
        hub.FixtureBackend(fake.root), arguments["repo"], arguments["sha"], models_dir, emit=events, stdin=None,
        **options,
    )  # fmt: skip
    assert status == 1
    assert [(e["event"], e["code"]) for e in events] == [("error", code)]
    assert fake.runs() == [] and list(models_dir.iterdir()) == []


@pytest.mark.parametrize(
    ("repo", "says"),
    [
        ("mradermacher/Qwen3.5-9B-USS-Emergent-i1-GGUF", "GGUF needs llama.cpp"),
        ("mlx-community/whisper-tiny-mlx-q4", "doesn't support model type 'whisper'"),
        ("mflux-community/z-image-turbo-mflux-q4", "Z-Image Turbo is built in"),
    ],
)
def test_install_refuses_what_qwartz_cant_run(models_dir, monkeypatch, repo, says):
    monkeypatch.setenv(hub_install.HF_COMMAND_ENV, json.dumps(["/nonexistent/hf"]))  # never reached
    sha = json.loads((FIXTURES / repo.replace("/", "--") / "info.json").read_text())["sha"]
    events = Events()
    status = hub_install.install(hub.FixtureBackend(FIXTURES), repo, sha, models_dir, emit=events, stdin=None)
    assert status == 1
    assert [(e["event"], e["code"]) for e in events] == [("error", "unsupported")]
    assert says in events[0]["message"]
    assert list(models_dir.iterdir()) == []


def test_a_repo_whose_config_names_a_model_file_is_refused(fake, models_dir):
    # mlx-lm would need trust_remote_code for it, and the chat worker always refuses such a folder: nothing is fetched.
    config = {"model_type": "llama", "model_file": "modeling_tiny.py", "quantization": {"group_size": 64, "bits": 4}}
    replace_file(fake, "config.json", json.dumps(config))
    code, events = run_install(fake, models_dir)
    message = "It needs its own Python code to run (model_file in config.json), which Qwartz never runs."
    assert (code, events) == (1, [{"event": "error", "code": "unsupported", "message": message}])
    assert fake.runs() == [] and list(models_dir.iterdir()) == []


@pytest.mark.parametrize(
    "name",
    [
        INSTALL_RECORD,
        hub.INSTALL_LOCK,
        # macOS's volumes ignore case (and Unicode normalization), so these are the same paths as Qwartz's own.
        ".Qwartz-Install.lock",
        ".QWARTZ-INSTALL.JSON",
        ".qwartz-install.json.TMP",
        ".qwartz-install.locK",  # KELVIN SIGN, which folds to k
        ".Cache/huggingface/download/config.json.metadata",
        ".CACHE",
        # Every top-level name Qwartz may keep later.
        ".qwartz-anything",
    ],
)
def test_repo_files_named_like_qwartz_records_are_refused(fake, models_dir, name):
    info_path = fake.root / REPO.replace("/", "--") / "info.json"
    info = json.loads(info_path.read_text())
    info["siblings"].append({"rfilename": name, "size": 10})
    info_path.write_text(json.dumps(info))
    code, events = run_install(fake, models_dir)
    assert (code, events[-1]["code"]) == (1, "unsupported")
    assert name in events[-1]["message"]
    assert fake.runs() == [] and list(models_dir.iterdir()) == []


@pytest.mark.parametrize("name", ["docs/.qwartz-install.json", "sub/.cache/x.json", ".qwartz", ".cached", "cache"])
def test_names_like_qwartz_records_elsewhere_are_installed(fake, models_dir, name):
    replace_file(fake, name, "{}")
    code, events = run_install(fake, models_dir)
    assert code == 0 and events[-1]["event"] == "installed", events
    assert (models_dir / NAME / name).read_text() == "{}"


# The command line -------------------------------------------------------------------------------------------------


def test_main_runs_install(fake, models_dir, capsys, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))  # no real descriptor: not watched
    argv = ["--fake", str(fake.root), "install", "--repo", REPO, "--revision", SHA, "--models-dir", str(models_dir)]
    assert hub.main(argv) == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events[0]["event"] == "plan" and events[-1]["event"] == "installed"
    # Errors exit 1 with the error last; --revision and --models-dir are required (usage errors exit 2).
    assert hub.main([*argv[:6], "main", *argv[7:]]) == 1
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["code"] == "bad_request"
    assert hub.main(argv[:-2]) == 2
    assert hub.main([*argv[:5], *argv[7:]]) == 2
    assert capsys.readouterr().out == ""
