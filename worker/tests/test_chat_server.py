"""The chat worker with the fake chat engine (docs/PROTOCOL.md: Chat worker; Fake chat engine): load, unload and
chat through the server, streamed channels, tool calls, cancel, busy and the chat errors. Folders hold tiny
stand-in files, never real weights."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from conftest import chat_worker_with, make_builtin_chat_folder, make_chat_folder

from qwartz import protocol, registry
from qwartz.catalog import INSTALL_RECORD
from qwartz.engine import Cancelled
from qwartz.protocol import ErrorCode, ProtocolError, Request

BIG, SMALL = "deepseek-v4-qwen3.5-9b", "phi-3.5-mini"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "generate_image",
            "description": "Make an image on the user's Mac.",
            "parameters": {
                "type": "object",
                "properties": {"prompt": {"type": "string"}, "negativePrompt": {"type": "string"}},
                "required": ["prompt"],
                "additionalProperties": False,
            },
        },
    }
]


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def chat_args(model: str, *messages: dict, **overrides) -> dict:
    return {
        "model": model,
        "messages": list(messages),
        "tools": None,
        "think": False,
        "sampling": None,
        "max_tokens": 512,
        "context_limit": 4096,
        "cache_key": None,
        **overrides,
    }


def deltas(events: list[dict], channel: str) -> list[str]:
    return [e["text"] for e in events if e["event"] == "chat_delta" and e["channel"] == channel]


def kinds(events: list[dict]) -> list[str]:
    return [e["event"] for e in events]


def chat(worker, model: str, *messages: dict, **overrides) -> list[dict]:
    """Every event for one chat request, up to its terminal event."""
    return worker.until_terminal(worker.send("chat", **chat_args(model, *messages, **overrides)))


def loaded(worker, models_dir, key: str) -> None:
    make_builtin_chat_folder(models_dir, key)
    worker.load(key)
    assert worker.wait_for("stats")["model"] == key


# Load and unload --------------------------------------------------------------------------------------------


class TestLoad:
    def test_load_reports_folder_bits_and_context_limit(self, chat_worker, models_dir):
        folder = make_builtin_chat_folder(models_dir, SMALL)
        request_id = chat_worker.send("load", model=SMALL)
        event = chat_worker.wait_for("loaded", request_id)
        assert event == {
            "v": 1,
            "id": request_id,
            "event": "loaded",
            "model": SMALL,
            "checkpoint": str(folder),
            "bits": 4,
            "lazy": False,
            "context_limit": 4096,
        }
        stats = chat_worker.wait_for("stats")
        assert stats["id"] is None and (stats["model"], stats["checkpoint"]) == (SMALL, str(folder))
        assert stats["mlx_active_gb"] > 0

    def test_custom_chat_folder_loads(self, chat_worker, models_dir):
        folder = make_chat_folder(models_dir, "chatty")
        event = chat_worker.load("custom:chatty")
        assert (event["model"], event["checkpoint"], event["context_limit"]) == ("custom:chatty", str(folder), 8192)

    def test_builtin_not_installed_is_model_missing(self, chat_worker):
        error = chat_worker.wait_for("error", chat_worker.send("load", model=BIG))
        assert error["code"] == "model_missing" and "DeepSeek-V4 Qwen3.5 9B isn't installed" in error["message"]

    def test_unknown_key_and_unusable_folder_are_bad_requests(self, chat_worker, models_dir):
        error = chat_worker.wait_for("error", chat_worker.send("load", model="llama-9000"))
        assert error["code"] == "bad_request" and "llama-9000" in error["message"]
        make_chat_folder(models_dir, "half", missing=(2,))
        error = chat_worker.wait_for("error", chat_worker.send("load", model="custom:half"))
        assert error["code"] == "bad_request" and "Incomplete" in error["message"]

    def test_too_big_refuses_load(self, chat_worker, models_dir, monkeypatch):
        make_chat_folder(models_dir, "chatty")
        real = registry.get_chat_model
        monkeypatch.setattr(registry, "get_chat_model", lambda *a: replace(real(*a), resident_gb=20.0))
        error = chat_worker.wait_for("error", chat_worker.send("load", model="custom:chatty"))
        assert error["code"] == "too_big"
        assert error["message"] == "chatty needs about 20.0 GB; this Mac's GPU working set is 12.7 GB."
        stats = chat_worker.wait_for("stats")
        assert (stats["id"], stats["model"]) == (None, None)

    def test_too_big_message_for_a_builtin(self, models_dir):
        make_builtin_chat_folder(models_dir, BIG)
        w = chat_worker_with(models_dir, 0.005, working_set_gb=5.4)
        try:
            error = w.wait_for("error", w.send("load", model=BIG))
            assert error["code"] == "too_big"
            expected = "DeepSeek-V4 Qwen3.5 9B needs about 6.1 GB; this Mac's GPU working set is 5.4 GB."
            assert error["message"] == expected  # PROTOCOL.md's example
            assert w.wait_for("ready", w.send("hello"))["gpu_working_set_gb"] == 5.4
        finally:
            w.close()

    def test_model_file_needs_custom_code_and_is_unsupported(self, chat_worker, models_dir):
        config = {"model_type": "llama", "model_file": "modeling_mine.py", "quantization": {"bits": 4}}
        make_chat_folder(models_dir, "remote", files={"config.json": json.dumps(config)})
        error = chat_worker.wait_for("error", chat_worker.send("load", model="custom:remote"))
        assert error["code"] == "unsupported" and "model_file" in error["message"]

    def test_model_file_is_checked_before_model_type(self, chat_worker, models_dir):
        # mlx-lm reads model_file first and never looks up such a folder's model_type (mlx_lm/utils.py:458-472).
        record = {"status": "complete", "repo": "someone/mine", "sha": "0" * 40, "kind": "chat", "base": "my_arch"}
        config = {"model_type": "my_arch", "model_file": "modeling_mine.py", "quantization": {"bits": 4}}
        files = {"config.json": json.dumps(config), INSTALL_RECORD: json.dumps(record)}
        make_chat_folder(models_dir, "mine", files=files)
        error = chat_worker.wait_for("error", chat_worker.send("load", model="custom:mine"))
        assert error["code"] == "unsupported" and "needs its own Python code" in error["message"]

    def test_unsupported_model_type_in_a_recorded_folder(self, chat_worker, models_dir):
        # A complete install record makes it a chat folder whatever its model_type says.
        record = {"status": "complete", "repo": "someone/odd", "sha": "0" * 40, "kind": "chat", "base": "nonesuch"}
        make_chat_folder(models_dir, "odd", model_type="nonesuch", files={INSTALL_RECORD: json.dumps(record)})
        error = chat_worker.wait_for("error", chat_worker.send("load", model="custom:odd"))
        assert error["code"] == "bad_request" and "doesn't support model type 'nonesuch'" in error["message"]

    def test_a_refused_load_keeps_the_loaded_model(self, chat_worker, models_dir):
        loaded(chat_worker, models_dir, SMALL)
        assert chat_worker.wait_for("error", chat_worker.send("load", model=BIG))["code"] == "model_missing"
        assert chat_worker.wait_for("stats", chat_worker.send("stats"))["model"] == SMALL
        assert chat(chat_worker, SMALL, user("still here"))[-1]["finish_reason"] == "stop"

    def test_load_replaces_the_loaded_model(self, chat_worker, models_dir):
        loaded(chat_worker, models_dir, SMALL)
        loaded(chat_worker, models_dir, BIG)
        error = chat(chat_worker, SMALL, user("hi"))[-1]
        assert error["event"] == "error" and error["code"] == "not_loaded"

    def test_cancel_during_load(self, slow_chat_worker, models_dir):
        make_builtin_chat_folder(models_dir, SMALL)
        request_id = slow_chat_worker.send("load", model=SMALL)
        slow_chat_worker.send("cancel", target=request_id)
        events = slow_chat_worker.until_terminal(request_id)
        assert events[-1] == {"v": 1, "id": request_id, "event": "cancelled", "at_step": None}
        assert slow_chat_worker.wait_for("stats")["model"] is None

    def test_unload(self, chat_worker, models_dir):
        loaded(chat_worker, models_dir, SMALL)
        assert chat_worker.wait_for("unloaded", chat_worker.send("unload"))
        stats = chat_worker.wait_for("stats")
        assert (stats["id"], stats["model"], stats["checkpoint"], stats["mlx_active_gb"]) == (None, None, None, 0.0)
        error = chat(chat_worker, SMALL, user("hi"))[-1]
        assert error["code"] == "not_loaded"
        assert chat_worker.wait_for("unloaded", chat_worker.send("unload"))  # nothing loaded: still unloaded


class TestLoadHelpers:
    @pytest.mark.parametrize(
        "config, bits",
        [
            ({"model_type": "llama", "quantization": {"group_size": 64, "bits": 4}}, 4),
            ({"model_type": "llama", "quantization_config": {"quant_method": "awq", "bits": 8}}, 8),
            ({"model_type": "qwen3_5", "text_config": {"quantization_config": {"bits": 6}}}, 6),
            ({"model_type": "llama"}, None),
            ({"model_type": "llama", "quantization": {"bits": True}}, None),
        ],
    )
    def test_saved_chat_bits(self, tmp_path, config, bits):
        folder = make_chat_folder(tmp_path, files={"config.json": json.dumps(config)})
        assert registry.saved_chat_bits(folder) == bits
        assert registry.saved_chat_bits(tmp_path / "missing") is None

    def test_a_spec_without_a_folder_is_not_installed(self):
        with pytest.raises(ProtocolError) as info:
            registry.check_chat_load(registry.CHAT_MODELS[SMALL], 12.7, "a")
        assert (info.value.code, info.value.request_id) == (ErrorCode.MODEL_MISSING, "a")

    def test_the_working_set_check_can_be_skipped(self, models_dir):
        make_builtin_chat_folder(models_dir, BIG)
        spec = registry.get_chat_model(BIG, None, models_dir)
        registry.check_chat_load(spec, None)
        registry.check_chat_load(spec, spec.resident_gb)  # equal fits
        with pytest.raises(ProtocolError) as info:
            registry.check_chat_load(spec, spec.resident_gb - 0.1)
        assert info.value.code == ErrorCode.TOO_BIG


# Chat -------------------------------------------------------------------------------------------------------


class TestChat:
    def test_load_then_chat_streams_answer_words(self, chat_worker, models_dir):
        loaded(chat_worker, models_dir, SMALL)
        events = chat(chat_worker, SMALL, {"role": "system", "content": "Be brief."}, user("hello there"))
        assert kinds(events) == ["prompt_progress"] * 2 + ["chat_delta"] * 4 + ["chat_done"]
        assert [(e["done"], e["total"]) for e in events[:2]] == [(2, 4), (4, 4)]
        assert deltas(events, "answer") == ["You", " said:", " hello", " there"]
        assert deltas(events, "reasoning") == []
        done = events[-1]
        assert (done["finish_reason"], done["prompt_tokens"], done["generation_tokens"]) == ("stop", 4, 4)
        for key in ("prompt_tps", "generation_tps", "peak_memory"):
            assert done[key] is None or isinstance(done[key], (int, float))
        assert isinstance(done["peak_memory"], float)
        stats = chat_worker.wait_for("stats")
        assert (stats["id"], stats["model"]) == (None, SMALL)

    def test_think_streams_reasoning_first(self, chat_worker, models_dir):
        loaded(chat_worker, models_dir, BIG)
        events = chat(chat_worker, BIG, user("hi"), think=True)
        streamed = [(e["channel"], e["text"]) for e in events if e["event"] == "chat_delta"]
        assert streamed == [
            ("reasoning", "Thinking"),
            ("reasoning", " about"),
            ("reasoning", " it."),
            ("answer", "You"),
            ("answer", " said:"),
            ("answer", " hi"),
        ]
        assert events[-1]["generation_tokens"] == 6
        assert deltas(chat(chat_worker, BIG, user("hi"), think=False), "reasoning") == []

    def test_think_has_no_effect_without_thinking(self, chat_worker, models_dir):
        loaded(chat_worker, models_dir, SMALL)
        events = chat(chat_worker, SMALL, user("hi"), think=True)
        assert deltas(events, "reasoning") == [] and "".join(deltas(events, "answer")) == "You said: hi"

    def test_the_answer_keeps_the_users_spacing(self, chat_worker, models_dir):
        loaded(chat_worker, models_dir, SMALL)
        events = chat(chat_worker, SMALL, user("line one\nline  two"), {"role": "assistant", "content": "ok"})
        assert "".join(deltas(events, "answer")) == "You said: line one\nline  two"

    def test_tool_call_ends_turn(self, chat_worker, models_dir):
        loaded(chat_worker, models_dir, BIG)
        events = chat(chat_worker, BIG, user("Draw me a lighthouse at dusk"), tools=TOOLS)
        calls = [e for e in events if e["event"] == "tool_call"]
        assert [(c["call_id"], c["name"], c["arguments"]) for c in calls] == [
            ("call_1", "generate_image", {"prompt": "Draw me a lighthouse at dusk"})
        ]
        assert deltas(events, "answer") == []
        assert kinds(events)[-2:] == ["tool_call", "chat_done"]
        assert (events[-1]["finish_reason"], events[-1]["generation_tokens"]) == ("tool_calls", 1)
        # call_id counts on through the worker session; "image" triggers it too, in any case.
        events = chat(chat_worker, BIG, user("an IMAGE of a cat"), tools=TOOLS, think=True)
        assert deltas(events, "reasoning") == ["Thinking", " about", " it."]
        assert [e["call_id"] for e in events if e["event"] == "tool_call"] == ["call_2"]

    def test_twice_asks_for_two_images(self, chat_worker, models_dir):
        loaded(chat_worker, models_dir, BIG)
        events = chat(chat_worker, BIG, user("Draw TWICE a lighthouse"), tools=TOOLS)
        calls = [e["arguments"] for e in events if e["event"] == "tool_call"]
        assert calls == [{"prompt": "Draw TWICE a lighthouse", "count": 2}]

    def test_no_tools_no_call(self, chat_worker, models_dir):
        loaded(chat_worker, models_dir, BIG)
        events = chat(chat_worker, BIG, user("draw a cat"))
        assert "tool_call" not in kinds(events) and events[-1]["finish_reason"] == "stop"
        assert "".join(deltas(events, "answer")) == "You said: draw a cat"
        events = chat(chat_worker, BIG, user("draw a cat"), tools=[])  # an empty list counts as null
        assert "tool_call" not in kinds(events) and events[-1]["finish_reason"] == "stop"

    def test_tool_result_does_not_trigger_another_call(self, chat_worker, models_dir):
        loaded(chat_worker, models_dir, BIG)
        result = json.dumps({"ok": True, "model": "z-image-turbo", "images": ["/tmp/out/1.png"], "seconds": 6.1})
        events = chat(
            chat_worker,
            BIG,
            user("draw a lighthouse"),
            {
                "role": "assistant",
                "content": "Making it now.",
                "reasoning_content": "The user wants a lighthouse.",
                "tool_calls": [{"id": "call_1", "name": "generate_image", "arguments": {"prompt": "a lighthouse"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": result},
            tools=TOOLS,
        )
        assert "tool_call" not in kinds(events) and "tool_call_error" not in kinds(events)
        assert "".join(deltas(events, "answer")) == f"Here is what I made: {result[:60]}"
        assert events[-1]["finish_reason"] == "stop"

    def test_nonstop_calls_again_after_a_tool_result(self, chat_worker, models_dir):
        loaded(chat_worker, models_dir, BIG)
        ask = user("nonstop: a lighthouse")
        call = {"id": "call_1", "name": "generate_image", "arguments": {"prompt": "a lighthouse"}}
        result = {"role": "tool", "tool_call_id": "call_1", "content": '{"ok":false,"error":"Limit reached."}'}
        events = chat(chat_worker, BIG, ask, {"role": "assistant", "content": "", "tool_calls": [call]}, result, tools=TOOLS)
        calls = [(e["name"], e["arguments"]) for e in events if e["event"] == "tool_call"]
        assert calls == [("generate_image", {"prompt": "nonstop: a lighthouse"})]
        assert events[-1]["finish_reason"] == "tool_calls"
        # Without tools it answers, as any model does.
        events = chat(chat_worker, BIG, ask, {"role": "assistant", "content": "", "tool_calls": [call]}, result)
        assert "tool_call" not in kinds(events) and events[-1]["finish_reason"] == "stop"

    def test_badcall_gives_tool_call_error(self, chat_worker, models_dir):
        loaded(chat_worker, models_dir, BIG)
        events = chat(chat_worker, BIG, user("badcall: draw a cat"), tools=TOOLS)
        errors = [e for e in events if e["event"] == "tool_call_error"]
        assert [(e["raw"], e["reason"]) for e in errors] == [("<tool_call>oops", "No function provided.")]
        assert "tool_call" not in kinds(events)  # badcall wins over draw
        assert events[-1]["finish_reason"] == "tool_calls"

    def test_max_tokens_cuts_the_reply(self, chat_worker, models_dir):
        loaded(chat_worker, models_dir, SMALL)
        events = chat(chat_worker, SMALL, user("one two three"), max_tokens=2)
        assert deltas(events, "answer") == ["You", " said:"]
        assert (events[-1]["finish_reason"], events[-1]["generation_tokens"]) == ("length", 2)

    def test_a_cut_off_tool_call_is_dropped(self, chat_worker, models_dir):
        loaded(chat_worker, models_dir, BIG)
        events = chat(chat_worker, BIG, user("draw a cat"), tools=TOOLS, think=True, max_tokens=3)
        assert deltas(events, "reasoning") == ["Thinking", " about", " it."]
        assert "tool_call" not in kinds(events) and "tool_call_error" not in kinds(events)
        assert (events[-1]["finish_reason"], events[-1]["generation_tokens"]) == ("length", 3)


# Cancel and busy --------------------------------------------------------------------------------------------


class TestCancelAndBusy:
    def test_cancel_mid_stream_gives_cancelled_chat_done(self, slow_chat_worker, models_dir):
        w = slow_chat_worker
        loaded(w, models_dir, SMALL)
        words = " ".join(f"word{i}" for i in range(20))
        request_id = w.send("chat", **chat_args(SMALL, user(words)))
        w.wait_for("chat_delta", request_id)
        w.send("cancel", target=request_id)
        events = w.until_terminal(request_id)
        done = events[-1]
        assert (done["event"], done["finish_reason"], done["prompt_tokens"]) == ("chat_done", "cancelled", 20)
        assert 1 <= done["generation_tokens"] < 22
        assert done["generation_tokens"] == len(deltas(events, "answer")) + 1  # the first delta came before these
        assert "cancelled" not in kinds(events)
        # The model stays loaded.
        assert chat(w, SMALL, user("again"))[-1]["finish_reason"] == "stop"

    def test_cancel_during_prefill(self, slow_chat_worker, models_dir):
        w = slow_chat_worker
        loaded(w, models_dir, SMALL)
        request_id = w.send("chat", **chat_args(SMALL, user("a b c d e f")))
        w.wait_for("prompt_progress", request_id)
        w.send("cancel", target=request_id)
        events = w.until_terminal(request_id)
        assert "chat_delta" not in kinds(events)
        done = events[-1]
        assert (done["finish_reason"], done["prompt_tokens"], done["generation_tokens"]) == ("cancelled", 6, 0)
        assert done["generation_tps"] is None

    def test_shutdown_ends_a_chat_with_chat_done_cancelled(self, slow_chat_worker, models_dir):
        w = slow_chat_worker
        loaded(w, models_dir, SMALL)
        request_id = w.send("chat", **chat_args(SMALL, user(" ".join(["word"] * 30))))
        w.wait_for("chat_delta", request_id)
        bye_id = w.send("shutdown")
        assert w.until_terminal(request_id)[-1]["finish_reason"] == "cancelled"
        assert w.wait_for("bye", bye_id)

    def test_second_chat_while_busy_gets_busy(self, slow_chat_worker, models_dir):
        w = slow_chat_worker
        loaded(w, models_dir, SMALL)
        first = w.send("chat", **chat_args(SMALL, user("hello there, how are you today")))
        w.wait_for("chat_delta", first)
        second = w.send("chat", **chat_args(SMALL, user("me too")))
        busy = w.wait_for("error", second)
        assert busy["code"] == "busy" and first in busy["message"]
        assert w.wait_for("error", w.send("load", model=SMALL))["code"] == "busy"
        stats = w.wait_for("stats", w.send("stats"))  # immediate commands are answered while it chats
        assert stats["model"] == SMALL
        assert w.until_terminal(first)[-1]["finish_reason"] == "stop"

    def test_the_worker_is_free_before_any_terminal_event_goes_out(self, chat_worker, models_dir):
        """The app sends its next request the moment it reads a terminal event, so it must not get busy."""
        free_at_terminal = []
        write = chat_worker.sink.write

        def spy(data: bytes) -> int:
            message = json.loads(data)
            if message["event"] in ("loaded", "unloaded", "chat_done", "error"):
                free_at_terminal.append((message["event"], chat_worker.server._active_id))
            return write(data)

        chat_worker.sink.write = spy
        loaded(chat_worker, models_dir, SMALL)
        chat(chat_worker, SMALL, user("hi"))
        chat(chat_worker, SMALL, user("hi"), tools=TOOLS)  # refused: unsupported
        chat_worker.wait_for("unloaded", chat_worker.send("unload"))
        assert [event for event, _ in free_at_terminal] == ["loaded", "chat_done", "error", "unloaded"]
        assert all(active is None for _, active in free_at_terminal), free_at_terminal

    def test_an_engine_that_lets_cancelled_escape_still_ends_with_chat_done(self, chat_worker, models_dir, monkeypatch):
        loaded(chat_worker, models_dir, SMALL)

        def cancelled(spec, params, ctx):
            ctx.prompt_progress(3, 7)
            raise Cancelled()

        monkeypatch.setattr(chat_worker.server.engine, "chat", cancelled)
        events = chat(chat_worker, SMALL, user("hi"))
        assert kinds(events) == ["prompt_progress", "chat_done"]
        done = events[-1]
        assert (done["finish_reason"], done["prompt_tokens"], done["generation_tokens"]) == ("cancelled", 7, 0)
        assert (done["prompt_tps"], done["generation_tps"]) == (None, None)


# Errors -----------------------------------------------------------------------------------------------------


class TestErrors:
    def test_context_full_has_counts(self, chat_worker, models_dir):
        loaded(chat_worker, models_dir, SMALL)
        events = chat(chat_worker, SMALL, user(" ".join(["word"] * 300)), context_limit=256)
        assert kinds(events) == ["error"]  # refused before any prefill
        error = events[0]
        assert error["code"] == "context_full"
        assert error["message"] == "This chat is longer than the model's context (300 of 256 tokens)."
        assert (error["prompt_tokens"], error["limit"]) == (300, 256)
        assert chat_worker.wait_for("stats")["model"] == SMALL  # unsolicited, and still loaded

    def test_tools_to_phi_unsupported(self, chat_worker, models_dir):
        loaded(chat_worker, models_dir, SMALL)
        error = chat(chat_worker, SMALL, user("draw a cat"), tools=TOOLS)[-1]
        assert (error["event"], error["code"]) == ("error", "unsupported")
        assert "Phi-3.5 mini" in error["message"]

    def test_chat_before_load_not_loaded(self, chat_worker, models_dir):
        error = chat(chat_worker, SMALL, user("hi"))[-1]
        assert (error["event"], error["code"]) == ("error", "not_loaded")
        loaded(chat_worker, models_dir, SMALL)
        error = chat(chat_worker, BIG, user("hi"))[-1]
        assert error["code"] == "not_loaded" and BIG in error["message"]

    @pytest.mark.parametrize(
        "messages, field",
        [
            ([{"role": "robot", "content": "x"}], "messages[0].role"),
            ([{"role": "tool", "content": "x"}], "messages[0].tool_call_id"),
            ([{"role": "tool", "content": "x", "tool_call_id": ""}], "messages[0].tool_call_id"),
            (
                [
                    {"role": "user", "content": "draw"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "c1", "name": "generate_image", "arguments": '{"prompt": "x"}'}],
                    },
                ],
                "messages[1].tool_calls[0].arguments",
            ),
            (
                [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "arguments": {}}]}],
                "messages[0].tool_calls[0].name",
            ),
            ([{"role": "assistant", "content": "", "tool_calls": {"id": "c1"}}], "messages[0].tool_calls"),
            ([{"role": "user", "content": None}], "messages[0].content"),
            ([{"role": "user"}], "messages[0].content"),
            ([{"role": "user", "content": 5}], "messages[0].content"),
            ([{"role": "user", "content": "x", "reasoning_content": "hm"}], "messages[0].reasoning_content"),
            ([{"role": "assistant", "content": "x", "reasoning_content": 5}], "messages[0].reasoning_content"),
            (
                [{"role": "user", "content": "x", "tool_calls": [{"id": "c", "name": "n", "arguments": {}}]}],
                "messages[0].tool_calls",
            ),
            ([{"role": "user", "content": "x", "tool_call_id": "c1"}], "messages[0].tool_call_id"),
            ([{"role": "user", "content": "x", "tool_call_id": []}], "messages[0].tool_call_id"),
            ([{"role": "tool", "content": "x", "tool_call_id": 5}], "messages[0].tool_call_id"),
            (["hello"], "messages[0]"),
            ([], "messages"),
            ("hello", "messages"),
            (None, "messages"),
        ],
    )
    def test_messages_validation(self, chat_worker, messages, field):
        args = chat_args(SMALL)
        args["messages"] = messages
        error = chat_worker.wait_for("error", chat_worker.send("chat", **args))
        assert error["code"] == "bad_request"
        assert error["message"].startswith(f"chat: {field!r} ")

    @pytest.mark.parametrize(
        "overrides, field",
        [
            ({"max_tokens": 0}, "max_tokens"),
            ({"max_tokens": 32769}, "max_tokens"),
            ({"max_tokens": None}, "max_tokens"),
            ({"context_limit": 255}, "context_limit"),
            ({"context_limit": 131073}, "context_limit"),
            ({"context_limit": None}, "context_limit"),
            ({"think": "yes"}, "think"),
            ({"tools": {"type": "function"}}, "tools"),
            ({"tools": ["generate_image"]}, "tools"),
            ({"sampling": "greedy"}, "sampling"),
            ({"sampling": {"temperature": -0.1}}, "sampling.temperature"),
            ({"sampling": {"top_p": 1.5}}, "sampling.top_p"),
            ({"sampling": {"top_k": -1}}, "sampling.top_k"),
            ({"sampling": {"top_k": 2.5}}, "sampling.top_k"),
            ({"sampling": {"min_p": 2}}, "sampling.min_p"),
            ({"sampling": {"presence_penalty": "high"}}, "sampling.presence_penalty"),
            ({"sampling": {"repetition_penalty": 0}}, "sampling.repetition_penalty"),
            ({"sampling": {"temperature": 10**400}}, "sampling.temperature"),  # too large for a float
            ({"cache_key": 5}, "cache_key"),
            ({"cache_key": ""}, "cache_key"),
            ({"model": None}, "model"),
        ],
    )
    def test_parameter_validation(self, chat_worker, overrides, field):
        args = {**chat_args(SMALL, user("hi")), **overrides}
        error = chat_worker.wait_for("error", chat_worker.send("chat", **args))
        assert error["code"] == "bad_request" and error["message"].startswith(f"chat: {field!r} ")

    def test_load_needs_a_model(self, chat_worker):
        error = chat_worker.wait_for("error", chat_worker.send("load"))
        assert error["code"] == "bad_request" and "'model'" in error["message"]


# Parameters ---------------------------------------------------------------------------------------------------


class TestParams:
    def parse(self, cmd: str, **args):
        return protocol.parse_params(Request(id="a", cmd=cmd, args=args), "chat")

    def test_chat_params_are_typed(self):
        params = self.parse(
            "chat",
            **chat_args(
                BIG,
                {"role": "system", "content": ""},
                user("draw"),
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "hm",
                    "tool_calls": [{"id": "call_1", "name": "generate_image", "arguments": {"negativePrompt": "x"}}],
                },
                {"role": "tool", "content": "{}", "tool_call_id": "call_1"},
                tools=TOOLS,
                think=True,
                sampling={"temperature": 0, "top_k": 20, "unknown": 1},
                cache_key="6F1C:deepseek-v4-qwen3.5-9b",
            ),
        )
        assert isinstance(params, protocol.ChatParams)
        assert (params.model, params.think, params.max_tokens, params.context_limit) == (BIG, True, 512, 4096)
        assert params.cache_key == "6F1C:deepseek-v4-qwen3.5-9b"
        assert params.tools == tuple(TOOLS)  # unchanged, keys included
        assert params.sampling == protocol.SamplingParams(temperature=0.0, top_k=20)
        system, asked, answered, result = params.messages
        assert system == protocol.ChatMessage(role="system", content="")
        assert answered.reasoning_content == "hm"
        assert answered.tool_calls == (
            protocol.ToolCall(id="call_1", name="generate_image", arguments={"negativePrompt": "x"}),
        )
        assert (result.role, result.tool_call_id) == ("tool", "call_1")
        assert (asked.reasoning_content, asked.tool_calls, asked.tool_call_id) == (None, (), None)

    def test_defaults_and_empty_values(self):
        args = {"model": SMALL, "messages": [user("hi")], "max_tokens": 1, "context_limit": 256}
        params = self.parse("chat", **args)
        assert (params.tools, params.think, params.sampling, params.cache_key) == (None, False, None, None)
        assert self.parse("chat", **args, tools=[]).tools is None
        # Fields of another role count as not given when they are null or empty.
        message = {"role": "user", "content": "hi", "reasoning_content": None, "tool_calls": [], "tool_call_id": None}
        assert self.parse("chat", **{**args, "messages": [message]}).messages[0] == protocol.ChatMessage("user", "hi")
        message = {"role": "user", "content": "hi", "reasoning_content": "", "tool_calls": None, "tool_call_id": ""}
        assert self.parse("chat", **{**args, "messages": [message]}).messages[0] == protocol.ChatMessage("user", "hi")

    def test_load_params(self):
        assert self.parse("load", model=BIG) == protocol.ChatLoadParams(model=BIG)
        for cmd in ("hello", "stats", "unload", "shutdown"):
            assert self.parse(cmd) is None

    def test_the_image_role_still_parses_its_own_load(self):
        params = protocol.parse_params(Request(id="a", cmd="load", args={"model": "z-image-turbo"}))
        assert isinstance(params, protocol.LoadParams)
        with pytest.raises(ProtocolError) as info:
            protocol.parse_params(Request(id="a", cmd="load", args={}), "chat")
        assert info.value.code == ErrorCode.BAD_REQUEST


# The entry point ----------------------------------------------------------------------------------------------


def test_chat_role_with_the_fake_engine_runs_as_a_child_process(tmp_path):
    from test_subprocess import Child

    folder = make_builtin_chat_folder(tmp_path, SMALL)
    child = Child("--role", "chat", "--models-dir", str(tmp_path))
    try:
        child.send({"id": "1", "cmd": "hello"})
        ready = child.wait_for("ready", "1")
        assert (ready["role"], ready["engine"], ready["gpu_working_set_gb"]) == ("chat", "fake", 12.7)
        child.send({"id": "2", "cmd": "load", "model": SMALL})
        assert child.wait_for("loaded", "2")["checkpoint"] == str(folder)
        child.send({"id": "3", "cmd": "chat", **chat_args(SMALL, user("hello"))})
        assert child.wait_for("chat_done", "3")["finish_reason"] == "stop"
        child.send({"id": "4", "cmd": "shutdown"})
        child.wait_for("bye", "4")
        assert child.finish() == 0
        for line in child.raw:
            assert json.loads(line)["v"] == 1
    finally:
        if child.proc.poll() is None:
            child.proc.kill()
            child.proc.wait()
