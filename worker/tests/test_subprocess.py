"""End to end: `python -m qwartz --engine fake` as a real child process, the way the app runs it."""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading

import pytest


class Child:
    def __init__(self, *extra: str, setup: str = ""):
        """`python -m qwartz --engine fake …`. With `setup`, the child runs that code first (a test's own change to
        an engine class), then the same entry point with the same arguments."""
        args = ["--engine", "fake", "--fake-step-delay", "0.01", *extra]
        if setup:
            entry = "\nimport sys\nfrom qwartz.__main__ import main\nsys.exit(main(sys.argv[1:]))\n"
            command = [sys.executable, "-c", setup + entry, *args]
        else:
            command = [sys.executable, "-m", "qwartz", *args]
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.lines: queue.Queue = queue.Queue()
        self.raw: list[bytes] = []
        self.skipped: list[dict] = []  # events wait_for passed over, so a later wait_for still finds them
        self.stderr = b""
        threading.Thread(target=self._pump_stdout, daemon=True).start()
        self._stderr_pump = threading.Thread(target=self._pump_stderr, daemon=True)
        self._stderr_pump.start()

    def _pump_stdout(self) -> None:
        for line in self.proc.stdout:
            self.raw.append(line)
            self.lines.put(line)

    def _pump_stderr(self) -> None:
        self.stderr = self.proc.stderr.read()

    def send(self, message: dict) -> None:
        self.send_raw((json.dumps({"v": 1, **message}) + "\n").encode())

    def send_raw(self, data: bytes) -> None:
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def wait_for(self, event: str, request_id: str, timeout: float = 20.0) -> dict:
        for message in self.skipped:
            if message["event"] == event and message["id"] == request_id:
                self.skipped.remove(message)
                return message
        while True:
            try:
                message = json.loads(self.lines.get(timeout=timeout))
            except queue.Empty:
                raise AssertionError(f"no {event!r} for {request_id!r}; saw {self.skipped}") from None
            if message["event"] == event and message["id"] == request_id:
                return message
            self.skipped.append(message)

    def finish(self, timeout: float = 10.0) -> int:
        code = self.proc.wait(timeout=timeout)
        self.proc.stdout.close()
        self._stderr_pump.join(timeout)
        return code

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()


@pytest.fixture
def child():
    c = Child("--fake-noisy")
    yield c
    c.kill()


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


# Engine classes changed inside the child, before main() creates the engine: the product code has no test path.
_MEMORY_FAILS = """
from qwartz.engine_fake import FakeEngine

def memory(self):
    raise RuntimeError("memory figures failed")

FakeEngine.memory = memory
"""

_UNLOAD_CALLS_INPUT = """
import sys
from qwartz.engine_chat_fake import FakeChatEngine
from qwartz.engine_fake import FakeEngine

def calls_input(unload):
    def wrapper(self):
        # What library code does when it asks a question, like transformers' trust_remote_code prompt.
        try:
            answer = input("Do you wish to run the custom code? [y/N] ")
        except EOFError:
            answer = "<EOF>"
        sys.stderr.write(f"input() in unload returned {answer!r}\\n")
        sys.stderr.flush()
        unload(self)
    return wrapper

FakeEngine.unload = calls_input(FakeEngine.unload)
FakeChatEngine.unload = calls_input(FakeChatEngine.unload)
"""


def test_an_exception_escaping_run_exits_with_1_instead_of_aborting():
    # The unsolicited stats after `unload` reads the engine's memory outside the work item's error handling, so
    # this exception leaves Server.run() while the reader thread is blocked on the open request pipe.
    worker = Child(setup=_MEMORY_FAILS)
    try:
        worker.send({"id": "1", "cmd": "unload"})
        worker.wait_for("unloaded", "1")
        assert worker.finish() == 1  # not -6 (SIGABRT at interpreter finalization)
        log = worker.stderr.decode()
        assert "the worker loop failed" in log and "RuntimeError: memory figures failed" in log
        assert "Fatal Python error" not in log
    finally:
        worker.kill()


@pytest.mark.parametrize("role", ["image", "chat"])
def test_library_code_that_reads_stdin_gets_eof_and_never_takes_a_request(role):
    worker = Child("--role", role, setup=_UNLOAD_CALLS_INPUT)
    try:
        # Both lines in one write: the second is already in the pipe while the engine's unload runs.
        unload = json.dumps({"v": 1, "id": "1", "cmd": "unload"})
        stats = json.dumps({"v": 1, "id": "2", "cmd": "stats"})
        worker.send_raw(f"{unload}\n{stats}\n".encode())
        worker.wait_for("unloaded", "1", timeout=10)
        worker.wait_for("stats", "2", timeout=10)
        worker.send({"id": "3", "cmd": "shutdown"})
        worker.wait_for("bye", "3")
        assert worker.finish() == 0
        assert "input() in unload returned '<EOF>'" in worker.stderr.decode()
        assert all(json.loads(line)["event"] != "error" for line in worker.raw)
    finally:
        worker.kill()


def test_protect_stdin_keeps_the_requests_for_the_protocol_reader():
    script = """
import json, os, sys
from qwartz.__main__ import protect_stdin

requests = protect_stdin()
try:
    input()
    by_input = "a line"
except EOFError:
    by_input = "EOF"
print(json.dumps({
    "input": by_input,
    "sys.stdin": sys.stdin.read(),
    "fd 0": os.read(0, 1024).decode(),
    "requests": [requests.readline().decode(), requests.readline().decode(), requests.readline().decode()],
    "inherited by children": os.get_inheritable(requests.fileno()),
}), flush=True)
"""
    result = subprocess.run(
        [sys.executable, "-c", script], input=b"first\nsecond\n", capture_output=True, timeout=60
    )
    assert result.returncode == 0, result.stderr.decode()
    assert json.loads(result.stdout) == {
        "input": "EOF",
        "sys.stdin": "",
        "fd 0": "",
        "requests": ["first\n", "second\n", ""],
        "inherited by children": False,
    }
