"""Shared fixtures: an in-process worker with the fake engine, driven like the app drives the real one."""

from __future__ import annotations

import contextlib
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from PIL import Image

from qwartz.catalog import INSTALL_RECORD
from qwartz.engine_chat_fake import FakeChatEngine
from qwartz.engine_fake import FakeEngine
from qwartz.registry import CHAT_MODELS
from qwartz.server import Emitter, Server

TERMINAL_EVENTS = ("done", "cancelled", "error", "chat_done")


class EventSink:
    """A writable binary stream that splits protocol lines and parses each one into a queue."""

    def __init__(self):
        self.events: queue.Queue = queue.Queue()
        self.raw_lines: list[bytes] = []
        self._buffer = b""

    def write(self, data: bytes) -> int:
        self._buffer += data
        while b"\n" in self._buffer:
            line, self._buffer = self._buffer.split(b"\n", 1)
            self.raw_lines.append(line)
            self.events.put(json.loads(line))
        return len(data)

    def flush(self) -> None:
        pass


class Worker:
    def __init__(self, engine, models_dir: Path | None = None, role: str = "image"):
        read_fd, write_fd = os.pipe()
        self._stdin = os.fdopen(write_fd, "wb")
        self.sink = EventSink()
        self.server = Server(engine, os.fdopen(read_fd, "rb"), Emitter(self.sink), models_dir=models_dir, role=role)
        self.exit_code: int | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._next_id = 0

    def _run(self) -> None:
        self.exit_code = self.server.run()

    def send(self, cmd: str, **fields) -> str:
        self._next_id += 1
        request_id = f"r{self._next_id}"
        self.send_raw(json.dumps({"v": 1, "id": request_id, "cmd": cmd, **fields}).encode())
        return request_id

    def send_raw(self, line: bytes) -> None:
        self._stdin.write(line + b"\n")
        self._stdin.flush()

    def next_event(self, timeout: float = 5.0) -> dict:
        return self.sink.events.get(timeout=timeout)

    def wait_for(self, event: str, request_id: str | None = None, timeout: float = 10.0) -> dict:
        """Skip events until one matches; fail with the skipped ones if it never comes."""
        skipped = []
        while True:
            try:
                message = self.next_event(timeout)
            except queue.Empty:
                raise AssertionError(f"no {event!r} for {request_id!r}; saw {skipped}") from None
            if message["event"] == event and (request_id is None or message["id"] == request_id):
                return message
            skipped.append(message)

    def until_terminal(self, request_id: str, timeout: float = 10.0) -> list[dict]:
        """Every event for request_id, in order, up to and including its done/cancelled/error."""
        events = []
        while True:
            try:
                message = self.next_event(timeout)
            except queue.Empty:
                raise AssertionError(f"{request_id!r} never finished; saw {events}") from None
            if message["id"] != request_id:
                continue
            events.append(message)
            if message["event"] in TERMINAL_EVENTS:
                return events

    def load(self, model: str = "z-image-turbo") -> dict:
        request_id = self.send("load", model=model)
        return self.wait_for("loaded", request_id)

    def close(self) -> None:
        try:
            self._stdin.close()
        except OSError:
            pass
        self._thread.join(timeout=5)

    @property
    def finished(self) -> bool:
        return not self._thread.is_alive()

    def join(self, timeout: float = 5.0) -> None:
        self._thread.join(timeout)


@pytest.fixture
def worker():
    w = Worker(FakeEngine(step_delay=0.005))
    yield w
    w.close()


@pytest.fixture
def slow_worker():
    """Steps slow enough to cancel, or to send a second job into, while the first runs."""
    w = Worker(FakeEngine(step_delay=0.15))
    yield w
    w.close()


@pytest.fixture
def out(tmp_path: Path) -> Path:
    directory = tmp_path / "out"
    directory.mkdir()
    return directory


@pytest.fixture
def reference(tmp_path: Path) -> str:
    path = tmp_path / "reference.png"
    Image.new("RGB", (300, 200), (200, 40, 40)).save(path)
    return str(path)


def make_model_folder(
    root: Path,
    name: str,
    components: tuple[str, ...] = ("transformer", "vae", "text_encoder"),
    bits: int | None = 4,
    files: dict[str, str] | None = None,
) -> Path:
    """A stand-in for a saved mflux model: tiny .safetensors shards and index files, no real weights."""
    folder = root / name
    folder.mkdir(parents=True)
    for component in components:
        (folder / component).mkdir()
        (folder / component / "0.safetensors").write_bytes(b"x" * 100)
        metadata = {"quantization_level": str(bits)} if bits is not None else {}
        index = {"metadata": metadata, "weight_map": {}}
        (folder / component / "model.safetensors.index.json").write_text(json.dumps(index))
    for relative, text in (files or {}).items():
        (folder / relative).write_text(text)
    return folder


def make_chat_folder(
    root: Path,
    name: str = "chatty",
    shards: int = 2,
    missing: tuple[int, ...] = (),
    model_type: str = "llama",
    files: dict[str, str] | None = None,
) -> Path:
    """A stand-in for an mlx-lm model folder: config.json, an index and tiny shards (1000 bytes each, numbered
    from 1; those in `missing` left out), no real weights. `files` adds more, at paths relative to the folder."""
    folder = root / name
    folder.mkdir(parents=True)
    config = {"model_type": model_type, "quantization": {"group_size": 64, "bits": 4}}
    (folder / "config.json").write_text(json.dumps(config))
    names = [f"model-{i:05d}-of-{shards:05d}.safetensors" for i in range(1, shards + 1)]
    index = {"metadata": {}, "weight_map": {f"layers.{i}.weight": n for i, n in enumerate(names)}}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))
    for i, shard in enumerate(names, start=1):
        if i not in missing:
            (folder / shard).write_bytes(b"w" * 1000)
    for relative, text in (files or {}).items():
        (folder / relative).parent.mkdir(parents=True, exist_ok=True)
        (folder / relative).write_text(text)
    return folder


# The mlx-lm model type of each built-in chat model (RECON §17).
BUILTIN_CHAT_TYPES = {"deepseek-v4-qwen3.5-9b": "qwen3_5", "phi-3.5-mini": "phi3"}


def make_builtin_chat_folder(root: Path, key: str) -> Path:
    """A stand-in for a built-in chat model installed by the hub helper: its folder name, model type and a complete
    install record naming its repo, so `registry.scan_chat` finds it. No real weights."""
    spec = CHAT_MODELS[key]
    record = {
        "status": "complete", "repo": spec.repo, "sha": spec.revision, "kind": "chat", "base": BUILTIN_CHAT_TYPES[key],
        "include": [], "exclude": [], "files": {}, "pid": 4321, "started": "2026-12-13T10:00:00Z",
        "finished": "2026-12-13T10:05:00Z",
    }  # fmt: skip
    return make_chat_folder(
        root, spec.folder_name, model_type=BUILTIN_CHAT_TYPES[key], files={INSTALL_RECORD: json.dumps(record)}
    )


def chat_worker_with(models_dir: Path, step_delay: float, **engine_args) -> Worker:
    """An in-process chat worker with the fake chat engine."""
    return Worker(FakeChatEngine(step_delay=step_delay, **engine_args), models_dir=models_dir, role="chat")


@pytest.fixture
def chat_worker(models_dir: Path):
    w = chat_worker_with(models_dir, 0.005)
    yield w
    w.close()


@pytest.fixture
def slow_chat_worker(models_dir: Path):
    """Words slow enough to cancel, or to send a second request into, while a chat runs."""
    w = chat_worker_with(models_dir, 0.15)
    yield w
    w.close()


@contextlib.contextmanager
def flock_held_by_another_process(path: Path, mode: str):
    """`path` flock'ed ("LOCK_EX" or "LOCK_SH") by a child process until the block ends."""
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import fcntl, os, sys\n"
         "fd = os.open(sys.argv[1], os.O_RDWR)\n"
         "fcntl.flock(fd, getattr(fcntl, sys.argv[2]))\n"
         "print('locked', flush=True)\n"
         "sys.stdin.read()\n",
         str(path), mode],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        assert holder.stdout.readline().strip() == "locked"
        yield
    finally:
        holder.stdin.close()
        holder.wait(5)


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "models"
    directory.mkdir()
    return directory


@pytest.fixture
def custom_worker(models_dir: Path):
    w = Worker(FakeEngine(step_delay=0.005), models_dir=models_dir)
    yield w
    w.close()
