"""Download bookkeeping and the download child process, offline: no request reaches Hugging Face."""

from __future__ import annotations

import os
import sys
import textwrap
import time
from pathlib import Path

import pytest

from qwartz import downloads
from qwartz.engine import Cancelled
from qwartz.protocol import ErrorCode, ProtocolError

REPO = "org/model"
COMMIT = "c" * 40


@pytest.fixture
def cache(tmp_path, monkeypatch) -> Path:
    hub = tmp_path / "hub"
    monkeypatch.setattr(downloads, "HF_HUB_CACHE", str(hub))
    monkeypatch.setattr(downloads, "MANIFEST_DIR", tmp_path / "manifests")
    return hub


@pytest.fixture
def no_network(monkeypatch):
    import huggingface_hub

    def refuse(*args, **kwargs):
        raise AssertionError("tried to reach Hugging Face")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", refuse)


def write_snapshot(files: dict[str, int]) -> Path:
    snapshot = downloads.snapshot_path(REPO, COMMIT)
    for name, size in files.items():
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * size)
    return snapshot


def fake_child(monkeypatch, body: str) -> None:
    """Replace the real download child with a script; `emit(obj)` writes one JSON line."""
    script = "import json, os, signal, sys, time\ndef emit(obj):\n    print(json.dumps(obj), flush=True)\n" + textwrap.dedent(body)
    monkeypatch.setattr(downloads, "_child_command", lambda *a: [sys.executable, "-c", script])


class TestCompleteness:
    def test_complete_only_with_manifest_and_every_file_at_size(self, cache):
        files = {"transformer/a.safetensors": 10, "vae/config.json": 3}
        write_snapshot(files)
        assert not downloads.is_complete(REPO, COMMIT)  # files alone: no manifest yet
        downloads._write_manifest(REPO, COMMIT, files)
        assert downloads.is_complete(REPO, COMMIT)

    def test_a_short_or_missing_file_is_incomplete(self, cache):
        files = {"transformer/a.safetensors": 10, "vae/config.json": 3}
        snapshot = write_snapshot(files)
        downloads._write_manifest(REPO, COMMIT, files)
        (snapshot / "transformer/a.safetensors").write_bytes(b"x" * 4)
        assert not downloads.is_complete(REPO, COMMIT)
        (snapshot / "transformer/a.safetensors").unlink()
        assert not downloads.is_complete(REPO, COMMIT)

    def test_unpinned_repo_follows_the_cached_main_ref(self, cache):
        files = {"model.safetensors": 5}
        write_snapshot(files)
        downloads._write_manifest(REPO, COMMIT, files)
        assert not downloads.is_complete(REPO, None)
        ref = downloads.repo_cache_dir(REPO) / "refs" / "main"
        ref.parent.mkdir(parents=True)
        ref.write_text(COMMIT)
        assert downloads.is_complete(REPO, None)

    def test_complete_weights_load_without_network(self, cache, no_network):
        files = {"transformer/a.safetensors": 10, "vae/b.safetensors": 6}
        snapshot = write_snapshot(files)
        downloads._write_manifest(REPO, COMMIT, files)
        progress = []
        path, size = downloads.fetch(REPO, COMMIT, ["*"], lambda d, t: progress.append((d, t)), lambda: None)
        assert (path, size) == (snapshot, 16)
        assert progress == []  # nothing to download, so no progress events


class TestChildProcess:
    def run(self, already=100, total=1100, cancel_after=None):
        seen = []

        def on_progress(done, total_):
            seen.append(done)
            if cancel_after is not None and len(seen) >= cancel_after:
                raise Cancelled()

        downloads._run_child(REPO, COMMIT, ["*"], already, total, on_progress, lambda: None)
        return seen

    def test_progress_adds_to_bytes_already_on_disk(self, monkeypatch):
        fake_child(monkeypatch, """
            for done in (250, 500, 1000):
                emit({"done": done})
        """)
        assert self.run() == [350, 600, 1100]

    def test_progress_never_exceeds_the_total(self, monkeypatch):
        fake_child(monkeypatch, 'emit({"done": 5000})\n')
        assert self.run() == [1100]

    def test_cancel_terminates_the_child_promptly(self, monkeypatch, tmp_path):
        pid_file = tmp_path / "pid"
        fake_child(monkeypatch, f"""
            open({str(pid_file)!r}, "w").write(str(os.getpid()))
            n = 0
            while True:
                n += 10
                emit({{"done": n}})
                time.sleep(0.02)
        """)
        started = time.monotonic()
        with pytest.raises(Cancelled):
            self.run(cancel_after=3)
        assert time.monotonic() - started < 2
        assert not _alive(int(pid_file.read_text()))

    def test_a_child_ignoring_sigterm_is_killed(self, monkeypatch, tmp_path):
        monkeypatch.setattr(downloads, "STOP_GRACE_SECONDS", 0.3)
        pid_file = tmp_path / "pid"
        fake_child(monkeypatch, f"""
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            open({str(pid_file)!r}, "w").write(str(os.getpid()))
            while True:
                emit({{"done": 1}})
                time.sleep(0.02)
        """)
        with pytest.raises(Cancelled):
            self.run(cancel_after=2)
        assert not _alive(int(pid_file.read_text()))

    def test_cancel_works_while_the_child_is_silent(self, monkeypatch):
        fake_child(monkeypatch, "time.sleep(60)\n")
        flag = {"calls": 0}

        def check_cancel():
            flag["calls"] += 1
            if flag["calls"] > 2:
                raise Cancelled()

        started = time.monotonic()
        with pytest.raises(Cancelled):
            downloads._run_child(REPO, COMMIT, ["*"], 0, 10, lambda d, t: None, check_cancel)
        assert time.monotonic() - started < 2

    def test_child_error_becomes_a_protocol_error(self, monkeypatch):
        fake_child(monkeypatch, """
            emit({"error": "download_failed", "message": "Could not reach Hugging Face."})
            sys.exit(1)
        """)
        with pytest.raises(ProtocolError) as info:
            self.run()
        assert info.value.code == ErrorCode.DOWNLOAD_FAILED
        assert info.value.message == "Could not reach Hugging Face."

    def test_child_crash_without_a_message(self, monkeypatch):
        fake_child(monkeypatch, "os._exit(3)\n")
        with pytest.raises(ProtocolError) as info:
            self.run()
        assert info.value.code == ErrorCode.DOWNLOAD_FAILED
        assert "exit 3" in info.value.message


class TestDisk:
    def test_not_enough_space_is_disk_full(self, cache, monkeypatch):
        import shutil

        monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(100 * 10**9, 96 * 10**9, 4 * 10**9))
        downloads._check_disk(10**9)  # 1 GB + 2 GiB headroom fits in 4 GB
        with pytest.raises(ProtocolError) as info:
            downloads._check_disk(2 * 10**9 + 10**8)
        assert info.value.code == ErrorCode.DISK_FULL
        assert "4.0 GB is free" in info.value.message


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie still answers kill(0); `ps` tells whether it really runs.
    state = os.popen(f"ps -o stat= -p {pid}").read().strip()
    return bool(state) and not state.startswith("Z")


class TestLeftovers:
    def test_a_cancelled_attempt_leaves_no_temp_files_and_stale_ones_are_swept(self, cache, monkeypatch):
        from types import SimpleNamespace

        import huggingface_hub

        plan = [SimpleNamespace(commit_hash=COMMIT, file_size=100, filename="transformer/a.safetensors", will_download=True)]
        monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: plan)
        blobs = downloads.repo_cache_dir(REPO) / "blobs"
        blobs.mkdir(parents=True)
        stale, fresh = blobs / "aaa.11111111.incomplete", blobs / "bbb.22222222.incomplete"
        stale.write_bytes(b"x")
        fresh.write_bytes(b"x")  # e.g. another live download: recent, so it is left alone
        os.utime(stale, (time.time() - 2 * 3600,) * 2)
        fake_child(monkeypatch, f"""
            open({str(blobs / "ccc.33333333.incomplete")!r}, "wb").write(b"partial")
            emit({{"done": 7}})
            time.sleep(60)
        """)

        def cancel_on_progress(done, total):
            if done:
                raise Cancelled()

        with pytest.raises(Cancelled):
            downloads.fetch(REPO, COMMIT, ["*"], cancel_on_progress, lambda: None)
        assert sorted(p.name for p in blobs.iterdir()) == [fresh.name]
