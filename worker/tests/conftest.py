"""Shared fixtures: an in-process worker with the fake engine, driven like the app drives the real one."""

from __future__ import annotations

import json
import os
import queue
import threading
from pathlib import Path

import pytest
from PIL import Image

from qwartz.engine_fake import FakeEngine
from qwartz.server import Emitter, Server

TERMINAL_EVENTS = ("done", "cancelled", "error")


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
    def __init__(self, engine: FakeEngine):
        read_fd, write_fd = os.pipe()
        self._stdin = os.fdopen(write_fd, "wb")
        self.sink = EventSink()
        self.server = Server(engine, os.fdopen(read_fd, "rb"), Emitter(self.sink))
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
