"""End to end: `python -m qwartz --engine fake` as a real child process, the way the app runs it."""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading

import pytest


class Child:
    def __init__(self, *extra: str):
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "qwartz", "--engine", "fake", "--fake-step-delay", "0.01", *extra],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.lines: queue.Queue = queue.Queue()
        self.raw: list[bytes] = []
        self.stderr = b""
        threading.Thread(target=self._pump_stdout, daemon=True).start()
        threading.Thread(target=self._pump_stderr, daemon=True).start()

    def _pump_stdout(self) -> None:
        for line in self.proc.stdout:
            self.raw.append(line)
            self.lines.put(line)

    def _pump_stderr(self) -> None:
        self.stderr = self.proc.stderr.read()

    def send(self, message: dict) -> None:
        self.proc.stdin.write((json.dumps({"v": 1, **message}) + "\n").encode())
        self.proc.stdin.flush()

    def wait_for(self, event: str, request_id: str, timeout: float = 20.0) -> dict:
        while True:
            try:
                message = json.loads(self.lines.get(timeout=timeout))
            except queue.Empty:
                raise AssertionError(f"no {event!r} for {request_id!r}") from None
            if message["event"] == event and message["id"] == request_id:
                return message

    def finish(self, timeout: float = 10.0) -> int:
        code = self.proc.wait(timeout=timeout)
        self.proc.stdout.close()
        return code


@pytest.fixture
def child():
    c = Child("--fake-noisy")
    yield c
    if c.proc.poll() is None:
        c.proc.kill()
        c.proc.wait()


def test_full_session_keeps_stdout_pure_protocol(child, tmp_path):
    child.send({"id": "1", "cmd": "hello"})
    assert child.wait_for("ready", "1")["engine"] == "fake"
    child.send({"id": "2", "cmd": "load", "model": "qwen-image-2.1-turbo"})
    child.wait_for("loaded", "2")
    output = tmp_path / "x.png"
    child.send({"id": "3", "cmd": "generate", "prompt": "a red fox", "seed": 5, "steps": 3, "width": 256, "height": 256, "output_path": str(output)})
    assert child.wait_for("done", "3")["path"] == str(output)
    child.send({"id": "4", "cmd": "shutdown"})
    child.wait_for("bye", "4")
    assert child.finish() == 0

    # The noisy fake engine wrote to fd 1 with print() and os.write(1, ...): none of it may reach stdout.
    for line in child.raw:
        message = json.loads(line)
        assert message["v"] == 1 and "event" in message
    assert b"python print on step 1" in child.stderr
    assert b"raw fd-1 write on step 3" in child.stderr
    assert output.is_file()


def test_closing_stdin_exits_cleanly():
    child = Child()
    child.send({"id": "1", "cmd": "hello"})
    child.wait_for("ready", "1")
    child.proc.stdin.close()
    assert child.finish() == 0


def test_models_dir_flag_reaches_the_server(tmp_path):
    from conftest import make_model_folder

    make_model_folder(tmp_path, "my_qwen-image-2.1-turbo")
    worker = Child("--models-dir", str(tmp_path))
    try:
        worker.send({"v": 1, "id": "1", "cmd": "hello"})
        assert worker.wait_for("ready", "1")["models_dir"] == str(tmp_path)
        worker.send({"v": 1, "id": "2", "cmd": "models"})
        keys = [m["key"] for m in worker.wait_for("models", "2")["models"]]
        assert "custom:my_qwen-image-2.1-turbo" in keys
        worker.send({"v": 1, "id": "3", "cmd": "shutdown"})
        assert worker.finish() == 0
    finally:
        if worker.proc.poll() is None:
            worker.proc.kill()
