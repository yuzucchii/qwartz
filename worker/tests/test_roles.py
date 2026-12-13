"""Worker roles (PROTOCOL.md: Transport, Concurrency, Chat worker): one server framework, a command table per role,
a role-aware `ready`, error events with extra fields, and the --role/--engine pairs the entry point accepts."""

from __future__ import annotations

import io
import json
import subprocess
import sys

import pytest

from conftest import EventSink, Worker
from qwartz import __main__ as entry
from qwartz import protocol
from qwartz.engine_fake import FakeEngine
from qwartz.protocol import ErrorCode, ProtocolError, Request
from qwartz.server import Emitter, Server


class StubChatEngine:
    """The least a chat-role server asks of its engine: ready's facts, memory figures, unload and error mapping."""

    name = "fake"

    def __init__(self):
        self.unloads = 0

    def info(self) -> dict:
        return {
            "engine": "fake",
            "mlx": None,
            "mlx_lm": None,
            "python": "3.13.0",
            "chip": "Stub Silicon",
            "ram_gb": 16,
            "gpu_working_set_gb": 12.7,
        }

    def memory(self) -> dict:
        return {"mlx_active_gb": 0.0, "mlx_cache_gb": 0.0, "mlx_peak_gb": 0.0}

    def unload(self) -> None:
        self.unloads += 1

    def classify_error(self, error: BaseException) -> ErrorCode | None:
        return None


@pytest.fixture
def stub_chat_worker(models_dir):
    w = Worker(StubChatEngine(), models_dir=models_dir, role="chat")
    yield w
    w.close()


def line(cmd: str, **fields) -> bytes:
    return json.dumps({"v": 1, "id": "a", "cmd": cmd, **fields}).encode()


class TestTables:
    def test_each_role_has_its_own_commands(self):
        assert protocol.ROLE_COMMANDS["image"] == (
            frozenset({"hello", "models", "stats", "cancel"}),
            frozenset({"download", "load", "unload", "generate", "edit"}),
        )
        assert protocol.ROLE_COMMANDS["chat"] == (
            frozenset({"hello", "stats", "cancel"}),
            frozenset({"load", "unload", "chat"}),
        )

    @pytest.mark.parametrize(
        "role, cmd",
        [("chat", "generate"), ("chat", "edit"), ("chat", "models"), ("chat", "download"), ("image", "chat")],
    )
    def test_a_command_from_the_other_role_is_unknown(self, role, cmd):
        with pytest.raises(ProtocolError) as info:
            protocol.decode_request(line(cmd), role)
        assert (info.value.code, info.value.request_id) == (ErrorCode.UNKNOWN_COMMAND, "a")
        assert repr(cmd) in info.value.message

    @pytest.mark.parametrize("cmd", ["hello", "stats", "cancel", "load", "unload", "chat", "shutdown"])
    def test_chat_commands_decode_in_the_chat_role(self, cmd):
        assert protocol.decode_request(line(cmd), "chat").cmd == cmd

    def test_decode_and_parse_default_to_the_image_role(self):
        assert protocol.decode_request(line("generate")).cmd == "generate"
        with pytest.raises(ProtocolError) as info:
            protocol.decode_request(line("chat"))
        assert info.value.code == ErrorCode.UNKNOWN_COMMAND
        params = protocol.parse_params(Request(id="a", cmd="load", args={"model": "z-image-turbo"}))
        assert isinstance(params, protocol.LoadParams)

    def test_cancel_params_in_the_chat_role(self):
        params = protocol.parse_params(Request(id="a", cmd="cancel", args={"target": "3"}), "chat")
        assert params == protocol.CancelParams(target="3")
        with pytest.raises(ProtocolError) as info:
            protocol.parse_params(Request(id="a", cmd="cancel", args={}), "chat")
        assert info.value.code == ErrorCode.BAD_REQUEST

    def test_server_refuses_an_unknown_role(self):
        with pytest.raises(ValueError):
            Server(FakeEngine(), io.BytesIO(), Emitter(EventSink()), role="robot")


class TestReady:
    def test_image_ready_has_role(self, worker):
        ready = worker.wait_for("ready", worker.send("hello"))
        assert ready["role"] == "image"
        assert {"z_image", "qwen21"} <= set(ready["families"])
        assert ready["engine"] == "fake" and ready["protocol"] == 1

    def test_chat_ready_has_role_and_no_families(self, stub_chat_worker, models_dir):
        ready = stub_chat_worker.wait_for("ready", stub_chat_worker.send("hello"))
        assert (ready["role"], ready["protocol"], ready["engine"]) == ("chat", 1, "fake")
        assert isinstance(ready["pid"], int)
        assert "families" not in ready and "mflux" not in ready
        assert (ready["mlx_lm"], ready["gpu_working_set_gb"]) == (None, 12.7)
        assert ready["models_dir"] == str(models_dir)


class TestChatRole:
    def test_chat_role_rejects_generate_as_unknown_command(self, stub_chat_worker, tmp_path):
        w = stub_chat_worker
        image_args = {"model": "z-image-turbo", "prompt": "x", "seed": 1, "output_path": str(tmp_path / "a.png")}
        for cmd in ("generate", "edit", "models", "download"):
            error = w.wait_for("error", w.send(cmd, **image_args))
            assert error["code"] == "unknown_command" and repr(cmd) in error["message"]
        assert w.wait_for("ready", w.send("hello"))["role"] == "chat"  # still serving

    def test_image_role_rejects_chat_as_unknown_command(self, worker):
        request_id = worker.send("chat", model="phi-3.5-mini", messages=[{"role": "user", "content": "hi"}])
        assert worker.wait_for("error", request_id)["code"] == "unknown_command"

    def test_chat_role_answers_stats_and_unload(self, stub_chat_worker):
        w = stub_chat_worker
        stats = w.wait_for("stats", w.send("stats"))
        assert (stats["model"], stats["checkpoint"], stats["mlx_active_gb"]) == (None, None, 0.0)
        assert w.wait_for("unloaded", w.send("unload"))
        assert w.wait_for("stats")["id"] is None  # unsolicited, after every unload
        assert w.server.engine.unloads == 1

    def test_chat_role_cancel_of_nothing_is_ignored(self, stub_chat_worker):
        w = stub_chat_worker
        w.send("cancel", target="nope")
        hello_id = w.send("hello")
        first = w.next_event()
        assert (first["event"], first["id"]) == ("ready", hello_id)  # the cancel itself sent nothing

    def test_chat_role_shuts_down(self, stub_chat_worker):
        w = stub_chat_worker
        assert w.wait_for("bye", w.send("shutdown"))
        w.join()
        assert w.finished and w.exit_code == 0


class TestErrorExtras:
    def test_error_event_carries_extra_fields(self):
        event = protocol.error_event(ErrorCode.CONTEXT_FULL, "Too long.", "3", prompt_tokens=33012, limit=32768)
        assert event.count(b"\n") == 1
        assert json.loads(event) == {
            "v": 1,
            "id": "3",
            "event": "error",
            "code": "context_full",
            "message": "Too long.",
            "prompt_tokens": 33012,
            "limit": 32768,
        }
        plain = json.loads(protocol.error_event(ErrorCode.BUSY, "Busy.", None))
        assert plain == {"v": 1, "id": None, "event": "error", "code": "busy", "message": "Busy."}

    def test_new_error_codes(self):
        assert (ErrorCode.UNSUPPORTED, ErrorCode.TOO_BIG, ErrorCode.CONTEXT_FULL) == (
            "unsupported",
            "too_big",
            "context_full",
        )

    def test_protocol_error_extra(self):
        assert ProtocolError(ErrorCode.BAD_REQUEST, "x", "1").extra == {}
        error = ProtocolError(ErrorCode.CONTEXT_FULL, "y", "1", extra={"prompt_tokens": 5, "limit": 4})
        assert (error.code, error.message, error.request_id, error.extra) == (
            ErrorCode.CONTEXT_FULL,
            "y",
            "1",
            {"prompt_tokens": 5, "limit": 4},
        )

    def test_a_protocol_errors_extra_reaches_the_error_event(self, worker, monkeypatch):
        def refuse() -> None:
            raise ProtocolError(ErrorCode.CONTEXT_FULL, "Too long (5 of 4 tokens).", extra={"prompt_tokens": 5, "limit": 4})

        monkeypatch.setattr(worker.server.engine, "unload", refuse)
        request_id = worker.send("unload")
        error = worker.wait_for("error", request_id)
        assert (error["code"], error["message"]) == ("context_full", "Too long (5 of 4 tokens).")
        assert (error["prompt_tokens"], error["limit"]) == (5, 4)
        monkeypatch.undo()

    @pytest.mark.parametrize("key", ["v", "id", "event", "code", "message", "request_id"])
    def test_protocol_error_refuses_an_extra_that_would_replace_a_field_of_its_own(self, key):
        with pytest.raises(ValueError, match=key):
            ProtocolError(ErrorCode.CONTEXT_FULL, "m", "1", extra={key: "x", "limit": 4})

    @pytest.mark.parametrize("key", ["v", "id", "event", "code", "message", "request_id"])
    def test_error_event_refuses_an_extra_that_would_replace_a_field_of_its_own(self, key):
        with pytest.raises(ValueError, match=key):
            protocol.error_event(ErrorCode.CONTEXT_FULL, "m", "1", **{key: "x"})

    @pytest.mark.parametrize("key", ["v", "id", "event"])
    def test_encode_event_refuses_a_field_that_would_replace_the_envelope(self, key):
        with pytest.raises(ValueError, match=key):
            protocol.encode_event("loaded", "1", **{key: "x"})

    def test_a_bad_extra_is_an_internal_error_and_the_worker_keeps_serving(self, worker, monkeypatch):
        def refuse() -> None:
            raise ProtocolError(ErrorCode.CONTEXT_FULL, "Too long.", extra={"code": "oops", "limit": 4})

        monkeypatch.setattr(worker.server.engine, "unload", refuse)
        request_id = worker.send("unload")
        error = worker.wait_for("error", request_id)
        assert error["code"] == "internal" and error["id"] == request_id
        assert "code" in error["message"]
        monkeypatch.undo()
        assert worker.wait_for("unloaded", worker.send("unload"))


class TestEntryPoint:
    def test_main_rejects_mflux_engine_for_chat_role(self):
        result = subprocess.run(
            [sys.executable, "-m", "qwartz", "--role", "chat", "--engine", "mflux"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=60,
        )
        assert result.returncode == 2
        assert result.stdout == b""  # it stops before `ready`
        error_line = result.stderr.decode().strip().splitlines()[-1]
        assert "error:" in error_line and "unrecognized" not in error_line
        assert "--engine mflux" in error_line and "chat" in error_line

    @pytest.mark.parametrize(
        "argv",
        [["--role", "image", "--engine", "mlxlm"], ["--engine", "mlxlm"], ["--role", "chat", "--engine", "mflux"], ["--role", "robot"]],
    )
    def test_wrong_pairs_are_argparse_errors(self, argv, capsys):
        with pytest.raises(SystemExit) as info:
            entry.parse_args(argv)
        assert info.value.code == 2
        assert "error:" in capsys.readouterr().err

    @pytest.mark.parametrize(
        "argv, role, engine, delay",
        [
            ([], "image", "mflux", 0.05),
            (["--engine", "fake"], "image", "fake", 0.05),
            (["--role", "image", "--engine", "fake", "--fake-step-delay", "0.01"], "image", "fake", 0.01),
            (["--role", "chat"], "chat", "mlxlm", 0.02),
            (["--role", "chat", "--engine", "fake"], "chat", "fake", 0.02),
            (["--role", "chat", "--engine", "fake", "--fake-step-delay", "0.3"], "chat", "fake", 0.3),
        ],
    )
    def test_engine_and_step_delay_defaults_follow_the_role(self, argv, role, engine, delay):
        args = entry.parse_args(argv)
        assert (args.role, args.engine, args.fake_step_delay) == (role, engine, delay)
