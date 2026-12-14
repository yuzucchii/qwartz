"""The mlx-lm chat engine without weights: its pure helpers, its checks before a load, and its chat loop and prompt
cache driven through a fake backend (token lists instead of tensors). Nothing here imports mlx-lm into the test
process (it lowers RLIMIT_NOFILE for good at import); the one check of the real mlx-lm API runs in a child process.
"""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import weakref
from collections import deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import jinja2
import pytest
from conftest import make_builtin_chat_folder, make_chat_folder

from qwartz import engine_mlxlm, registry
from qwartz.chat_engine import ChatContext
from qwartz.engine import Cancelled, JobContext
from qwartz.engine_mlxlm import MlxChatEngine, build_template_messages, cache_file_name, make_sampling
from qwartz.protocol import ChatMessage, ChatParams, ErrorCode, ProtocolError, SamplingParams, ToolCall

BIG, SMALL = "deepseek-v4-qwen3.5-9b", "phi-3.5-mini"
TOOLS = (
    {
        "type": "function",
        "function": {
            "name": "generate_image",
            "description": "Make an image on the user's Mac.",
            "parameters": {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]},
        },
    },
)


def params(*messages: ChatMessage, **overrides) -> ChatParams:
    fields = {
        "model": BIG,
        "messages": messages,
        "tools": None,
        "think": False,
        "sampling": None,
        "max_tokens": 512,
        "context_limit": 4096,
        "cache_key": None,
        **overrides,
    }
    return ChatParams(**fields)


def user(text: str) -> ChatMessage:
    return ChatMessage(role="user", content=text)


def assistant(text: str, **fields) -> ChatMessage:
    return ChatMessage(role="assistant", content=text, **fields)


# Pure helpers -------------------------------------------------------------------------------------------------


def test_template_messages_object_arguments():
    call = ToolCall(id="call_1", name="generate_image", arguments={"prompt": "a cat", "negativePrompt": "dogs"})
    messages = build_template_messages(
        params(
            ChatMessage(role="system", content="Be brief."),
            user("draw a cat"),
            assistant("Making it.", reasoning_content="They want a cat.", tool_calls=(call,)),
            ChatMessage(role="tool", content='{"ok":true}', tool_call_id="call_1"),
        )
    )
    assert messages == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "draw a cat"},
        {
            "role": "assistant",
            "content": "Making it.",
            "reasoning_content": "They want a cat.",
            "tool_calls": [
                {
                    "type": "function",
                    "id": "call_1",
                    # An object, not a JSON string: Qwen's template renders only objects in the trained form.
                    "function": {"name": "generate_image", "arguments": {"prompt": "a cat", "negativePrompt": "dogs"}},
                }
            ],
        },
        {"role": "tool", "content": '{"ok":true}', "tool_call_id": "call_1"},
    ]


def test_phi_null_content_becomes_empty():
    # Phi's template does '<|assistant|>\n' + content, which fails on null. The parser never lets null through,
    # but the engine guards it anyway.
    messages = build_template_messages(params(user("hi"), ChatMessage(role="assistant", content=None), model=SMALL))
    assert messages[1] == {"role": "assistant", "content": ""}
    assert "reasoning_content" not in messages[1] and "tool_calls" not in messages[1]


class Recorder:
    """Stands in for mlx_lm.sample_utils: records what make_sampler and make_logits_processors were given."""

    def __init__(self):
        self.sampler_args: dict | None = None
        self.processor_args: dict | None = None

    def make_sampler(self, **kwargs):
        self.sampler_args = kwargs
        return "sampler"

    def make_logits_processors(self, **kwargs):
        self.processor_args = kwargs
        return ["processor"] if any(v is not None for v in kwargs.values()) else []


@pytest.fixture
def sampling(monkeypatch) -> Recorder:
    recorder = Recorder()
    monkeypatch.setattr(engine_mlxlm, "_sample_utils", lambda: recorder)
    return recorder


def test_sampling_uses_think_defaults(sampling):
    big = registry.CHAT_MODELS[BIG]
    assert make_sampling(None, big, True) == ("sampler", ["processor"])
    assert sampling.sampler_args == {"temp": 1.0, "top_p": 0.95, "min_p": 0.0, "top_k": 20}
    assert sampling.processor_args == {"repetition_penalty": None, "presence_penalty": 1.5}
    make_sampling(None, big, False)
    assert sampling.sampler_args == {"temp": 0.7, "top_p": 0.8, "min_p": 0.0, "top_k": 20}
    assert sampling.processor_args == {"repetition_penalty": None, "presence_penalty": 1.5}


def test_sampling_overrides_take_precedence_key_by_key(sampling):
    big = registry.CHAT_MODELS[BIG]
    make_sampling(SamplingParams(temperature=0.2, top_k=0, repetition_penalty=1.1), big, True)
    assert sampling.sampler_args == {"temp": 0.2, "top_p": 0.95, "min_p": 0.0, "top_k": 0}
    assert sampling.processor_args == {"repetition_penalty": 1.1, "presence_penalty": 1.5}


def test_sampling_off_values_reach_mlx_lm_as_off(sampling):
    big = registry.CHAT_MODELS[BIG]
    make_sampling(SamplingParams(presence_penalty=0.0, repetition_penalty=1.0), big, True)
    assert sampling.processor_args == {"repetition_penalty": None, "presence_penalty": None}
    # A top_k past the vocabulary would make mlx-lm raise at the first token; it means "off".
    make_sampling(SamplingParams(top_k=500_000), big, True, vocab_size=248_077)
    assert sampling.sampler_args["top_k"] == 0


def test_think_on_a_model_without_thinking_uses_its_plain_defaults(sampling):
    assert make_sampling(None, registry.CHAT_MODELS[SMALL], True) == ("sampler", [])
    assert sampling.sampler_args == {"temp": 0.0, "top_p": 0.0, "min_p": 0.0, "top_k": 0}  # greedy
    assert sampling.processor_args == {"repetition_penalty": None, "presence_penalty": None}


def test_cache_file_name_is_one_path_component():
    assert cache_file_name("6F1C2D3E:deepseek-v4-qwen3.5-9b") == "6F1C2D3E:deepseek-v4-qwen3.5-9b.safetensors"
    for key in ("../../etc/passwd", "a/b", ".hidden", "..", "x" * 500, "é ü"):
        name = cache_file_name(key)
        assert "/" not in name and not name.startswith(".") and len(name.encode()) <= 255
        assert name.endswith(".safetensors")
    assert cache_file_name("a/b") != cache_file_name("a%2Fb")  # quoting keeps distinct keys apart
    assert cache_file_name("x" * 500) != cache_file_name("x" * 501)


# A fake mlx-lm backend ---------------------------------------------------------------------------------------


class FakeTokenizer:
    """Words are tokens. Qwen-like: thinking opens in the generation prompt, tools render at the top, and tool calls
    are JSON between <tool_call> and </tool_call> (parsed with json.loads, so bad JSON fails like a real parser)."""

    def __init__(self, thinking: bool = True, tools: bool = True, vocab: int = 1000):
        self.has_thinking = thinking
        self.think_start = "<think>" if thinking else None
        self.think_end = "</think>" if thinking else None
        self.has_tool_calling = tools
        self.tool_call_start = "<tool_call>" if tools else None
        self.tool_call_end = "</tool_call>" if tools else None
        self.tool_parser = self._parse if tools else None
        self.vocab = vocab
        self.renders: list[dict] = []

    def __len__(self) -> int:
        return self.vocab

    @staticmethod
    def _parse(text: str, tools) -> dict:
        data = json.loads(text)
        return {"name": data["name"], "arguments": data["arguments"]}

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, enable_thinking=True, tokenize=True):
        assert tokenize
        self.renders.append({"messages": messages, "tools": tools, "generation": add_generation_prompt, "think": enable_thinking})
        tokens = ["<tools>"] if tools else []
        for m in messages:
            tokens += ["<|im_start|>", m["role"], *m["content"].split(), "<|im_end|>"]
        if add_generation_prompt:
            tokens += ["<|im_start|>", "assistant"]
            if self.has_thinking:
                tokens += ["<think>"] if enable_thinking else ["<think>", "</think>"]
        return tokens

    def _rfind(self, tokens, token) -> int:
        return max((i for i, t in enumerate(tokens) if t == token), default=-1)

    def rfind_think_start(self, tokens) -> int:
        return self._rfind(tokens, "<think>")

    def rfind_think_end(self, tokens) -> int:
        return self._rfind(tokens, "</think>")


class FakeCache:
    def __init__(self, tokens=(), trimmable: bool = False, copied: bool = False):
        self.tokens = list(tokens)
        self.trimmable = trimmable
        self.copied = copied


class FakeBackend:
    """mlx-lm as the engine sees it. `replies` holds one list of text pieces per chat; each piece is one token.
    Prefill appends tokens to the cache, two per chunk; generation appends one per piece, like mlx-lm, which feeds
    each sampled token back before yielding it."""

    def __init__(self, tokenizer: FakeTokenizer | None = None, trimmable: bool = False):
        self.tokenizer = tokenizer or FakeTokenizer()
        self.trimmable = trimmable
        # Like a RotatingKVCache (is_trimmable: offset < max_size): a trimmable cache stops being trimmable once it
        # holds this many tokens.
        self.trimmable_below: int | None = None
        self.replies: deque[list[str]] = deque()
        self.loads: list[str] = []
        self.prefilled: list[list] = []  # the tokens of each phase-one prefill
        self.generated_from: list[list] = []  # the prompt tail each generation started from
        self.penalty_contexts: list[list] = []  # the prompt tokens before that tail, for the penalties
        self.cache_at_generate: list[list] = []  # the tokens the cache held when each generation started
        self.closed = 0
        self.consumed = 0  # pieces the engine pulled from the stream
        self.frees = 0
        self.saved: dict[str, dict] = {}
        self.copies = 0
        self.clears = 0  # mx.clear_cache calls outside free()
        self.live_caches: list[weakref.ref] = []  # every cache new_cache made
        self.caches_alive_at_clear: list[int] = []  # how many of them were still referenced at each clear_cache
        self.on_piece = None  # called with each piece's index before it is yielded

    def info(self) -> dict:
        return {"mlx": "0.0-fake", "mlx_lm": "0.0-fake", "python": "3", "chip": "Fake", "ram_gb": 16, "gpu_working_set_gb": 12.7}

    def memory(self) -> dict:
        return {"mlx_active_gb": 1.0, "mlx_cache_gb": 0.0, "mlx_peak_gb": 1.5}

    def reset_peak(self) -> None:
        pass

    def peak_gb(self) -> float:
        return 1.5

    def load(self, path: str):
        self.loads.append(path)
        return SimpleNamespace(name="model"), self.tokenizer

    def free(self) -> None:
        self.frees += 1

    def new_cache(self, model) -> FakeCache:
        cache = FakeCache(trimmable=self.trimmable)
        self.live_caches.append(weakref.ref(cache))
        return cache

    def clear_cache(self) -> None:
        gc.collect()
        self.clears += 1
        self.caches_alive_at_clear.append(sum(ref() is not None for ref in self.live_caches))

    def session(self, model):
        return contextlib.nullcontext()

    def prefill(self, model, cache, tokens, on_progress) -> None:
        self.prefilled.append(list(tokens))
        for done in range(2, len(tokens) + 2, 2):
            cache.tokens += tokens[done - 2 : done]
            on_progress(min(done, len(tokens)))

    def generate(self, model, tokenizer, tokens, cache, *, max_tokens, sampler, logits_processors, penalty_context,
                 on_progress):  # fmt: skip
        self.generated_from.append(list(tokens))
        self.penalty_contexts.append(list(penalty_context))
        self.cache_at_generate.append(list(cache.tokens))
        pieces = self.replies.popleft()

        def stream():
            try:
                on_progress(0, len(tokens))
                cache.tokens += tokens
                on_progress(len(tokens), len(tokens))
                for i, piece in enumerate(pieces):
                    if self.on_piece is not None:
                        self.on_piece(i)
                    cache.tokens.append(f"gen{i}")
                    last = i + 1 == len(pieces) or i + 1 == max_tokens
                    self.consumed += 1
                    finish = ("length" if i + 1 == max_tokens else "stop") if last else None
                    yield SimpleNamespace(text=piece, finish_reason=finish, generation_tokens=i + 1, generation_tps=20.0)
                    if last:
                        return
            finally:
                self.closed += 1

        return stream()

    def trimmable_cache(self, cache) -> bool:
        return cache.trimmable and (self.trimmable_below is None or len(cache.tokens) < self.trimmable_below)

    def cache_tokens(self, cache) -> int | None:
        return len(cache.tokens)

    def trim(self, cache, count: int) -> None:
        del cache.tokens[len(cache.tokens) - count :]

    def copy(self, cache) -> FakeCache:
        self.copies += 1
        return FakeCache(cache.tokens, cache.trimmable, copied=True)

    def save(self, path: str, cache, metadata: dict) -> None:
        assert all(isinstance(v, str) for v in metadata.values())  # safetensors metadata is str -> str
        Path(path).write_text(json.dumps({"tokens": cache.tokens, "trimmable": cache.trimmable, "metadata": metadata}))
        self.saved[path] = metadata

    def restore(self, path: str):
        data = json.loads(Path(path).read_text())
        return FakeCache(data["tokens"], data["trimmable"]), data["metadata"]


class Events:
    def __init__(self):
        self.items: list[dict] = []

    def __call__(self, data: bytes) -> None:
        self.items.append(json.loads(data))

    def kinds(self) -> list[str]:
        return [e["event"] for e in self.items]

    def text(self, channel: str) -> str:
        return "".join(e["text"] for e in self.items if e["event"] == "chat_delta" and e["channel"] == channel)

    def of(self, kind: str) -> list[dict]:
        return [e for e in self.items if e["event"] == kind]


@pytest.fixture
def backend(sampling) -> FakeBackend:  # `sampling` keeps mlx_lm.sample_utils out of the test process
    return FakeBackend()


@pytest.fixture
def engine(backend, tmp_path) -> MlxChatEngine:
    return MlxChatEngine(cache_dir=tmp_path / "prompt-cache", backend=backend)


@pytest.fixture
def big(models_dir):
    make_builtin_chat_folder(models_dir, BIG)
    return registry.get_chat_model(BIG, None, models_dir)


def prompt_render(backend: FakeBackend) -> dict:
    """The last render of the prompt itself (the engine also renders the transcript without the generation prompt)."""
    return [r for r in backend.tokenizer.renders if r["generation"]][-1]


def load(engine, spec):
    return engine.load(spec, JobContext("load", lambda _: None, threading.Event()))


def run_chat(engine, spec, chat_params, cancel: threading.Event | None = None):
    events = Events()
    result = engine.chat(spec, chat_params, ChatContext("c", events, cancel or threading.Event()))
    return result, events


# Load -------------------------------------------------------------------------------------------------------


def test_load_refuses_model_file_key(engine, backend, tmp_path):
    folder = make_chat_folder(tmp_path, "custom-code", model_type="llama")
    config = json.loads((folder / "config.json").read_text())
    (folder / "config.json").write_text(json.dumps({**config, "model_file": "modeling_custom.py"}))
    spec = replace(registry.CHAT_MODELS[SMALL], path=str(folder))
    with pytest.raises(ProtocolError) as info:
        load(engine, spec)
    assert info.value.code == ErrorCode.UNSUPPORTED
    assert backend.loads == []  # refused before mlx-lm read anything


def test_load_needs_an_existing_folder_so_mlx_lm_never_downloads(engine, backend, tmp_path):
    for path in (None, str(tmp_path / "gone"), "digiflow/some-repo"):
        with pytest.raises(ProtocolError) as info:
            load(engine, replace(registry.CHAT_MODELS[BIG], path=path))
        assert info.value.code == ErrorCode.MODEL_MISSING
    assert backend.loads == []


def test_load_reads_the_folder_and_reports_its_bits(engine, backend, big):
    assert load(engine, big) == {"bits": 4}
    assert backend.loads == [big.path]


def test_a_cancel_that_arrives_during_load_frees_the_model(engine, backend, big):
    cancel = threading.Event()
    real_load = backend.load

    def slow_load(path):
        cancel.set()  # the app cancels while mlx-lm reads the weights
        return real_load(path)

    backend.load = slow_load
    with pytest.raises(Cancelled):
        engine.load(big, JobContext("load", lambda _: None, cancel))
    assert backend.frees >= 1
    with pytest.raises(ProtocolError) as info:
        run_chat(engine, big, params(user("hi")))
    assert info.value.code == ErrorCode.NOT_LOADED


class Weights:
    """Stands in for the model mlx_lm.load holds while it reads the tokenizer (weakref-able)."""


def test_a_load_that_fails_after_reading_the_weights_frees_them(engine, backend, big):
    # With lazy=False, mlx_lm.load reads every weight and only then loads the tokenizer (utils.py: load). If that
    # raises, the weights go to MLX's buffer cache, which only clear_cache returns. Until the error is handled, its
    # traceback holds load's frame and the model in it, so the engine clears those frames before it frees.
    weights: list[weakref.ref] = []

    def tokenizer_fails(path):
        model = Weights()
        weights.append(weakref.ref(model))
        raise OSError(f"Can't load tokenizer for '{path}'.")

    held_at_free: list[bool] = []

    def free() -> None:
        gc.collect()
        held_at_free.append(bool(weights) and weights[-1]() is not None)

    backend.load, backend.free = tokenizer_fails, free
    with pytest.raises(OSError):
        load(engine, big)
    assert held_at_free and held_at_free[-1] is False  # freed after the model was let go
    with pytest.raises(ProtocolError) as info:
        run_chat(engine, big, params(user("hi")))
    assert info.value.code == ErrorCode.NOT_LOADED


def test_unload_frees_memory_even_with_no_model_loaded(engine, backend, big):
    # After a failed load the app believes nothing is loaded; an unload must still return MLX's cache to the OS.
    engine.unload()
    assert backend.frees == 1
    backend.load = lambda path: (_ for _ in ()).throw(MemoryError())
    with pytest.raises(MemoryError):
        load(engine, big)
    frees = backend.frees
    engine.unload()
    assert backend.frees == frees + 1


def test_info_names_the_engine(engine):
    info = engine.info()
    assert info["engine"] == "mlxlm" and info["gpu_working_set_gb"] == 12.7
    assert set(engine.memory()) == {"mlx_active_gb", "mlx_cache_gb", "mlx_peak_gb"}


# Chat -------------------------------------------------------------------------------------------------------


def test_think_streams_reasoning_then_answer(engine, backend, big):
    load(engine, big)
    backend.replies.append(["The", " user", " says", " hi.", "\n", "</think>", "\n\n", "Hello", "!"])
    result, events = run_chat(engine, big, params(user("hi"), think=True))
    assert events.text("reasoning") == "The user says hi."
    assert events.text("answer") == "Hello!"
    assert events.kinds()[0] == "prompt_progress"
    assert (result.finish_reason, result.generation_tokens, result.generation_tps) == ("stop", 9, 20.0)
    render = prompt_render(backend)
    assert render["think"] is True and render["generation"] is True and render["tools"] is None


def test_without_think_everything_is_answer(engine, backend, big):
    load(engine, big)
    backend.replies.append(["Just", " this."])
    result, events = run_chat(engine, big, params(user("hi"), think=False))
    assert events.text("answer") == "Just this." and events.text("reasoning") == ""
    assert prompt_render(backend)["think"] is False


def test_prompt_progress_starts_at_zero_and_ends_at_the_total(engine, backend, big):
    load(engine, big)
    backend.replies.append(["ok"])
    result, events = run_chat(engine, big, params(user("one two three four five"), cache_key="k"))
    progress = [(e["done"], e["total"]) for e in events.of("prompt_progress")]
    total = result.prompt_tokens
    assert progress[0] == (0, total) and progress[-1] == (total, total)
    assert [d for d, _ in progress] == sorted(d for d, _ in progress)  # never goes back
    assert len(set(progress)) == len(progress)  # no repeats where the two prefill phases meet


def test_tool_call_parsed_and_generation_stops_at_its_end(engine, backend, big):
    load(engine, big)
    call = '<tool_call>{"name": "generate_image", "arguments": {"prompt": "a cat"}}</tool_call>'
    backend.replies.append(["Making", " it.", "\n\n", call[:30], call[30:], "never", " seen"])
    result, events = run_chat(engine, big, params(user("draw a cat"), tools=TOOLS))
    assert events.text("answer") == "Making it."
    assert [(e["name"], e["arguments"]) for e in events.of("tool_call")] == [("generate_image", {"prompt": "a cat"})]
    assert NINE_LETTERS_OR_DIGITS.fullmatch(events.of("tool_call")[0]["call_id"])
    assert result.finish_reason == "tool_calls"
    assert backend.consumed == 5 and backend.closed == 1  # the stream was closed at the end of the call
    assert prompt_render(backend)["tools"] == list(TOOLS)


# The call ids Mistral's chat templates take (PROTOCOL: tool_call).
NINE_LETTERS_OR_DIGITS = re.compile(r"[A-Za-z0-9]{9}")


def engine_call_ids(events: Events) -> list[str]:
    return [e["call_id"] for e in events.of("tool_call")]


def test_call_ids_are_unique_within_the_worker_session(engine, backend, big):
    load(engine, big)
    call = '<tool_call>{"name": "generate_image", "arguments": {"prompt": "x"}}</tool_call>'
    ids = []
    for _ in range(3):
        backend.replies.append([call])
        ids += engine_call_ids(run_chat(engine, big, params(user("draw"), tools=TOOLS))[1])
    assert len(ids) == len(set(ids)) == 3
    assert all(NINE_LETTERS_OR_DIGITS.fullmatch(i) for i in ids)


def test_an_unparseable_tool_call_gives_tool_call_error_with_the_raw_text(engine, backend, big):
    load(engine, big)
    backend.replies.append(["<tool_call>", "oops", "</tool_call>"])
    result, events = run_chat(engine, big, params(user("draw"), tools=TOOLS))
    errors = events.of("tool_call_error")
    assert [e["raw"] for e in errors] == ["<tool_call>oops</tool_call>"]
    assert errors[0]["reason"]
    assert result.finish_reason == "tool_calls" and events.of("tool_call") == []


@pytest.mark.parametrize(
    "body, reason",
    [
        ('{"name": "generate_image", "arguments": "not an object"}', "object"),
        ('{"name": "", "arguments": {}}', "name"),
        ('{"name": "generate_image", "arguments": {"steps": Infinity}}', "JSON"),
        # A lone surrogate from a JSON escape: the event can't be written as UTF-8 (PROTOCOL: Transport).
        ('{"name": "generate_image", "arguments": {"prompt": "\\ud800"}}', "JSON"),
    ],
)
def test_a_parsed_call_that_cant_be_sent_is_a_tool_call_error(engine, backend, big, body, reason):
    load(engine, big)
    backend.replies.append([f"<tool_call>{body}</tool_call>"])
    result, events = run_chat(engine, big, params(user("draw"), tools=TOOLS))
    assert events.of("tool_call") == []
    assert reason in events.of("tool_call_error")[0]["reason"]
    assert result.finish_reason == "tool_calls"


def test_a_call_whose_arguments_come_as_a_json_string_is_accepted(engine, backend, big):
    load(engine, big)
    body = json.dumps({"name": "generate_image", "arguments": json.dumps({"prompt": "x"})})
    backend.replies.append([f"<tool_call>{body}</tool_call>"])
    _, events = run_chat(engine, big, params(user("draw"), tools=TOOLS))
    assert events.of("tool_call")[0]["arguments"] == {"prompt": "x"}


def test_a_cut_off_tool_call_is_dropped_with_length(engine, backend, big):
    load(engine, big)
    backend.replies.append(["Sure.", " <tool_call>", '{"name": "gen', "erate_image"])
    result, events = run_chat(engine, big, params(user("draw"), tools=TOOLS, max_tokens=4))
    assert result.finish_reason == "length"
    assert events.of("tool_call") == [] and events.of("tool_call_error") == []
    assert events.text("answer") == "Sure."


def test_a_call_left_open_at_the_end_of_the_reply_is_still_parsed(engine, backend, big):
    load(engine, big)
    backend.replies.append(['<tool_call>{"name": "generate_image", "arguments": {"prompt": "x"}}'])
    result, events = run_chat(engine, big, params(user("draw"), tools=TOOLS))
    assert result.finish_reason == "tool_calls" and len(events.of("tool_call")) == 1


class MistralTokenizer(FakeTokenizer):
    """mlx-lm's mistral tool parser: `[TOOL_CALLS]` with an empty end marker (tool_parsers/mistral.py), so a call runs
    to the end of the reply; the body is a JSON list of calls, and a call keeps the `id` the model wrote."""

    def __init__(self):
        super().__init__(thinking=False)
        self.tool_call_start, self.tool_call_end = "[TOOL_CALLS]", ""
        self.tool_parser = self._parse_list

    @staticmethod
    def _parse_list(text: str, tools) -> dict | list:
        calls = []
        for c in json.loads(text):
            calls.append({"name": c["name"], "arguments": c["arguments"]})
            if isinstance(c.get("id"), str):
                calls[-1]["id"] = c["id"]
        return calls[0] if len(calls) == 1 else calls


class StrictIdMistralTokenizer(MistralTokenizer):
    """Mistral's published templates (Mistral-7B-Instruct-v0.3, Mistral-Nemo-Instruct-2407, Ministral-8B-2410, …)
    raise on any tool call id that isn't 9 letters or digits, in an assistant turn's calls and in a tool message."""

    def apply_chat_template(self, messages, **kwargs):
        for m in messages:
            ids = [c["id"] for c in m.get("tool_calls", ())] + ([m["tool_call_id"]] if "tool_call_id" in m else [])
            if not all(isinstance(i, str) and NINE_LETTERS_OR_DIGITS.fullmatch(i) for i in ids):
                raise jinja2.TemplateError("Tool call IDs should be alphanumeric strings with length 9!")
        return super().apply_chat_template(messages, **kwargs)


def mistral_call(**fields) -> list[str]:
    """A reply that is one call in Mistral's form."""
    return ["[TOOL_CALLS]", " " + json.dumps([{"name": "generate_image", "arguments": {"prompt": "a cat"}, **fields}])]


def test_call_ids_suit_templates_that_need_nine_letters_or_digits(engine, backend, big):
    backend.tokenizer = StrictIdMistralTokenizer()
    load(engine, big)
    backend.replies.append(mistral_call())
    _, events = run_chat(engine, big, params(user("draw a cat"), tools=TOOLS))
    (call_id,) = engine_call_ids(events)
    assert NINE_LETTERS_OR_DIGITS.fullmatch(call_id)
    # The app sends that id back as the past call's `id` and the result's `tool_call_id`: the template takes it.
    loop = (
        user("draw a cat"),
        assistant("", tool_calls=(ToolCall(call_id, "generate_image", {"prompt": "a cat"}),)),
        ChatMessage(role="tool", content="ok", tool_call_id=call_id),
    )
    backend.replies.append(["Here", " it", " is."])
    result, events = run_chat(engine, big, params(*loop, tools=TOOLS))
    assert result.finish_reason == "stop" and events.text("answer") == "Here it is."
    backend.replies.append(mistral_call())
    _, events = run_chat(engine, big, params(*loop, assistant("Here it is."), user("another"), tools=TOOLS))
    (second,) = engine_call_ids(events)
    assert NINE_LETTERS_OR_DIGITS.fullmatch(second) and second != call_id


def test_the_models_own_call_id_is_used_when_it_has_that_shape_and_is_new(engine, backend, big):
    backend.tokenizer = StrictIdMistralTokenizer()
    load(engine, big)
    ids = []
    for written in ("abcDEF123", "abcDEF123", "call_1", "abcdefghij", "abc-EF123"):
        backend.replies.append(mistral_call(id=written))
        ids += engine_call_ids(run_chat(engine, big, params(user("draw a cat"), tools=TOOLS))[1])
    assert ids[0] == "abcDEF123"
    assert len(set(ids)) == 5 and all(NINE_LETTERS_OR_DIGITS.fullmatch(i) for i in ids)  # unique in the session
    # An id the chat already holds (from an earlier worker session) is never handed out again: the app would have
    # to add a suffix to it, and the template would refuse that.
    held = "Xy7Pq2Rs9"
    earlier = (
        user("draw a dog"),
        assistant("", tool_calls=(ToolCall(held, "generate_image", {"prompt": "a dog"}),)),
        ChatMessage(role="tool", content="ok", tool_call_id=held),
        assistant("Done."),
        user("draw a cat"),
    )
    backend.replies.append(mistral_call(id=held))
    (fresh,) = engine_call_ids(run_chat(engine, big, params(*earlier, tools=TOOLS))[1])
    assert fresh != held and fresh not in ids and NINE_LETTERS_OR_DIGITS.fullmatch(fresh)


def test_a_tool_call_without_an_end_marker_is_parsed_at_the_end_of_the_reply(engine, backend, big):
    backend.tokenizer = MistralTokenizer()
    load(engine, big)
    body = '[{"name": "generate_image", "arguments": {"prompt": "a cat"}}]'
    backend.replies.append(["Sure.", " [TOOL_CALLS]", body[:20], body[20:]])
    result, events = run_chat(engine, big, params(user("draw a cat"), tools=TOOLS))
    assert events.of("tool_call_error") == []
    assert [(e["name"], e["arguments"]) for e in events.of("tool_call")] == [("generate_image", {"prompt": "a cat"})]
    assert result.finish_reason == "tool_calls" and events.text("answer") == "Sure."
    assert backend.consumed == 4  # the reply ran to its end
    # Cut off by max_tokens, the same call is dropped (PROTOCOL: finish_reason length).
    backend.replies.append(["Sure.", " [TOOL_CALLS]", body[:20], body[20:]])
    result, events = run_chat(engine, big, params(user("draw a cat"), tools=TOOLS, max_tokens=3))
    assert result.finish_reason == "length" and events.of("tool_call") == [] and events.of("tool_call_error") == []


def test_tool_markup_without_tools_is_answer_text(engine, backend, big):
    load(engine, big)
    backend.replies.append(["<tool_call>x</tool_call>"])
    result, events = run_chat(engine, big, params(user("hi")))
    assert result.finish_reason == "stop" and events.text("answer") == "<tool_call>x</tool_call>"


def test_tools_without_tool_calling_unsupported(engine, backend, big):
    backend.tokenizer = FakeTokenizer(tools=False)
    load(engine, big)
    with pytest.raises(ProtocolError) as info:
        run_chat(engine, big, params(user("draw"), tools=TOOLS))
    assert info.value.code == ErrorCode.UNSUPPORTED


def test_context_full_before_any_prefill(engine, backend, big):
    load(engine, big)
    with pytest.raises(ProtocolError) as info:
        run_chat(engine, big, params(user("word " * 300), context_limit=256))
    assert info.value.code == ErrorCode.CONTEXT_FULL
    assert info.value.extra == {"prompt_tokens": 307, "limit": 256}  # 300 words and 7 template tokens
    assert "307 of 256 tokens" in info.value.message
    assert backend.prefilled == [] and backend.generated_from == []


def test_a_template_error_is_a_bad_request(engine, backend, big):
    load(engine, big)

    def refuse(*args, **kwargs):
        raise ValueError("System message cannot contain images.")

    backend.tokenizer.apply_chat_template = refuse
    with pytest.raises(ProtocolError) as info:
        run_chat(engine, big, params(user("hi")))
    assert info.value.code == ErrorCode.BAD_REQUEST and "System message cannot contain images" in info.value.message


def test_chat_with_another_model_is_not_loaded(engine, backend, big, models_dir):
    load(engine, big)
    make_builtin_chat_folder(models_dir, SMALL)
    small = registry.get_chat_model(SMALL, None, models_dir)
    with pytest.raises(ProtocolError) as info:
        run_chat(engine, small, params(user("hi"), model=SMALL))
    assert info.value.code == ErrorCode.NOT_LOADED


def test_cancel_mid_stream_closes_the_stream(engine, backend, big):
    load(engine, big)
    cancel = threading.Event()
    backend.replies.append(["a", " b", " c", " d", " e"])
    backend.on_piece = lambda i: cancel.set() if i == 2 else None
    result, events = run_chat(engine, big, params(user("hi")), cancel)
    assert result.finish_reason == "cancelled"
    assert events.text("answer") == "a b"
    assert backend.closed == 1


def test_cancel_during_prefill(engine, backend, big):
    load(engine, big)
    cancel = threading.Event()
    cancel.set()
    result, events = run_chat(engine, big, params(user("one two three"), cache_key="k"), cancel)
    assert result.finish_reason == "cancelled"
    assert events.of("chat_delta") == [] and result.generation_tokens == 0
    assert result.prompt_tps is None and result.generation_tps is None
    # Nothing was read before the cancel, so nothing is kept: the next turn starts from nothing.
    backend.replies.append(["ok"])
    run_chat(engine, big, params(user("one two three"), cache_key="k"))
    assert backend.prefilled[-1][0] == "<|im_start|>"


# The prompt cache --------------------------------------------------------------------------------------------


def transcript(*turns: str) -> tuple[ChatMessage, ...]:
    """user, assistant, user, … from alternating texts."""
    return tuple(ChatMessage(role="user" if i % 2 == 0 else "assistant", content=t) for i, t in enumerate(turns))


@pytest.mark.parametrize("trimmable", [False, True], ids=["arrays-cache", "kv-cache"])
def test_next_turn_prefills_only_whats_new(engine, backend, big, trimmable):
    backend.trimmable = trimmable
    load(engine, big)
    backend.replies.append(["Fine", " thanks."])
    run_chat(engine, big, params(*transcript("how are you"), cache_key="chat-1:big"))
    first_prompt = backend.prefilled[-1] + backend.generated_from[-1]
    backend.replies.append(["Bye."])
    result, events = run_chat(engine, big, params(*transcript("how are you", "Fine thanks.", "bye now"), cache_key="chat-1:big"))
    # Only the assistant turn, the new user turn and the generation prompt went through the model.
    prefilled = backend.prefilled[-1] + backend.generated_from[-1]
    assert prefilled == ["<|im_start|>", "assistant", "Fine", "thanks.", "<|im_end|>", "<|im_start|>", "user", "bye", "now",
                         "<|im_end|>", "<|im_start|>", "assistant", "<think>", "</think>"]  # fmt: skip
    assert result.prompt_tokens == len(first_prompt) - 4 + len(prefilled)  # minus the first generation prompt
    progress = events.of("prompt_progress")
    assert progress[0]["done"] == 0 and progress[-1]["done"] == progress[-1]["total"] == len(prefilled)
    assert backend.copies == (0 if trimmable else 2)  # an untrimmable cache is copied at each snapshot


def test_the_penalties_see_the_same_tokens_whether_the_cache_was_used_or_not(engine, backend, big):
    # mlx-lm's presence and repetition penalties look at the last 20 tokens before each new one, prompt included.
    # Generation starts after the snapshot point, so the tokens before it are handed over for the penalties.
    load(engine, big)
    words = " ".join(f"w{i}" for i in range(100))
    backend.replies.extend([["ok"], ["ok"]])
    run_chat(engine, big, params(*transcript(words), cache_key="k"))
    prompt = backend.prefilled[-1] + backend.generated_from[-1]
    mark = len(backend.prefilled[-1])
    assert backend.penalty_contexts[-1] == prompt[mark - engine_mlxlm.PENALTY_CONTEXT : mark]
    assert len(backend.penalty_contexts[-1]) == engine_mlxlm.PENALTY_CONTEXT >= 20
    run_chat(engine, big, params(*transcript(words)))  # no cache key: the whole prompt goes to mlx-lm in one go
    assert backend.penalty_contexts[-1] == [] and backend.generated_from[-1] == prompt


def test_the_kept_cache_holds_exactly_the_transcript(engine, backend, big):
    for trimmable in (False, True):
        backend.trimmable = trimmable
        load(engine, big)
        backend.replies.append(["a", " b", " c"])
        run_chat(engine, big, params(*transcript("hello there"), cache_key=f"k-{trimmable}"))
        snapshot = engine._snapshot
        assert snapshot.tokens == ["<|im_start|>", "user", "hello", "there", "<|im_end|>"]
        assert snapshot.cache.tokens == snapshot.tokens  # no generation prompt, no reply
        engine.unload()


def test_a_cache_that_stops_being_trimmable_during_the_reply_is_never_kept_with_the_reply_in_it(engine, backend, big):
    # A RotatingKVCache can be trimmed only until its window fills (is_trimmable: offset < max_size). Trimmable at
    # the snapshot point, it is kept without a copy; if the reply fills the window, it can't be trimmed back, and
    # keeping it would leave the generation prompt and the reply ahead of the next turn's new tokens.
    backend.trimmable, backend.trimmable_below = True, 8
    load(engine, big)
    backend.replies.append(["a", " b", " c"])
    run_chat(engine, big, params(*transcript("hello there"), cache_key="k"))  # 5 transcript tokens, 12 after the reply
    snapshot = engine._snapshot
    assert snapshot is None or snapshot.cache.tokens == snapshot.tokens
    backend.replies.append(["ok"])
    run_chat(engine, big, params(*transcript("hello there", "a b c", "more"), cache_key="k"))
    assert not any(str(t).startswith("gen") for t in backend.cache_at_generate[-1])  # no stale reply in the cache
    assert backend.cache_at_generate[-1][:4] == ["<|im_start|>", "user", "hello", "there"]


@pytest.mark.parametrize("trimmable", [False, True], ids=["arrays-cache", "kv-cache"])
def test_generation_always_starts_from_a_cache_holding_exactly_the_prompt_before_it(engine, backend, big, trimmable):
    backend.trimmable = trimmable
    load(engine, big)
    turns = ["how are you"]
    for reply in (["Fine", " thanks."], ["Sure."], ["Bye."]):
        backend.replies.append(reply)
        run_chat(engine, big, params(*transcript(*turns), cache_key="k"))
        prompt = backend.tokenizer.apply_chat_template(build_template_messages(params(*transcript(*turns))),
                                                       add_generation_prompt=True, enable_thinking=False)  # fmt: skip
        assert backend.cache_at_generate[-1] + backend.generated_from[-1] == prompt
        turns += ["".join(reply), "go on"]


def test_the_buffer_cache_is_cleared_after_each_chat_with_the_live_cache_let_go(engine, backend, big):
    # The live cache and the prefill's arrays go to MLX's buffer cache when the chat ends; mlx-lm clears it during a
    # reply but not at its end, so the worker would hold it while the model stays loaded.
    load(engine, big)
    backend.replies.extend([["ok"], ["ok"], ["a", " b"]])
    run_chat(engine, big, params(user("hi")))  # no cache key: nothing is kept
    assert backend.clears == 1 and backend.caches_alive_at_clear[-1] == 0
    run_chat(engine, big, params(*transcript("hi"), cache_key="k"))  # the copy is kept; the live cache is not
    assert backend.clears == 2 and backend.caches_alive_at_clear[-1] == 0 and engine._snapshot.cache.copied
    cancel = threading.Event()
    backend.on_piece = lambda i: cancel.set() if i == 1 else None
    result, _ = run_chat(engine, big, params(*transcript("hi", "ok", "more"), cache_key="k"), cancel)
    assert result.finish_reason == "cancelled" and backend.clears == 3


def test_a_different_transcript_rebuilds_the_cache(engine, backend, big):
    load(engine, big)
    backend.replies.append(["one"])
    run_chat(engine, big, params(*transcript("first question"), cache_key="k"))
    backend.replies.append(["two"])
    run_chat(engine, big, params(*transcript("edited question", "one", "next"), cache_key="k"))
    assert backend.prefilled[-1][:4] == ["<|im_start|>", "user", "edited", "question"]


def test_another_cache_key_or_none_never_reuses(engine, backend, big):
    load(engine, big)
    backend.replies.extend([["one"], ["two"], ["three"]])
    run_chat(engine, big, params(*transcript("q"), cache_key="chat-a"))
    run_chat(engine, big, params(*transcript("q", "one", "more"), cache_key="chat-b"))
    assert backend.prefilled[-1][0] == "<|im_start|>" and backend.prefilled[-1][2] == "q"
    run_chat(engine, big, params(*transcript("q", "one", "more", "two", "again"), cache_key=None))
    assert backend.generated_from[-1][:3] == ["<|im_start|>", "user", "q"]  # all of it, in one go
    assert engine._snapshot.cache_key == "chat-b"  # a request without a key leaves the kept cache alone


@pytest.mark.parametrize("trimmable", [False, True], ids=["arrays-cache", "kv-cache"])
@pytest.mark.parametrize("cancel_at", [1, 3], ids=["before-the-prefill", "after-two-chunks"])
def test_a_cancel_during_the_prefill_keeps_the_conversations_cache(engine, backend, big, trimmable, cancel_at):
    # The prefill stops only between whole chunks, so the cache then holds exactly the tokens read so far: the
    # conversation's cache from the turn before, and whatever of the new turn got through.
    backend.trimmable = trimmable
    load(engine, big)
    words = " ".join(f"w{i}" for i in range(100))
    backend.replies.append(["ok"])
    run_chat(engine, big, params(*transcript(words), cache_key="k"))
    kept = len(engine._snapshot.tokens)
    more = params(*transcript(words, "ok", " ".join(f"n{i}" for i in range(50))), cache_key="k")
    cancel, events = threading.Event(), Events()

    def emit(data: bytes) -> None:
        events(data)
        if len(events.of("prompt_progress")) == cancel_at:  # the Stop lands here
            cancel.set()

    result = engine.chat(big, more, ChatContext("c", emit, cancel))
    assert result.finish_reason == "cancelled"
    snapshot = engine._snapshot
    assert snapshot is not None and snapshot.cache_key == "k"
    assert snapshot.cache.tokens == snapshot.tokens and len(snapshot.tokens) >= kept
    backend.replies.append(["ok"])
    result, events = run_chat(engine, big, more)  # the same message, sent again
    assert events.of("prompt_progress")[-1]["total"] <= result.prompt_tokens - kept


class QwenLikeTokenizer(FakeTokenizer):
    """Like Qwen3.5's template: an assistant turn after the last user message (the current tool loop) carries its
    reasoning in `<think> … </think>`, and older ones lose it. So once the next user message comes, the tool loop's
    own turns render differently, and only the transcript up to the last user message still starts the prompt."""

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, enable_thinking=True, tokenize=True):
        assert tokenize
        self.renders.append({"messages": messages, "tools": tools, "generation": add_generation_prompt, "think": enable_thinking})
        last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
        tokens = ["<tools>"] if tools else []
        for i, m in enumerate(messages):
            tokens += ["<|im_start|>", m["role"]]
            if m["role"] == "assistant" and i > last_user:
                tokens += ["<think>", *m.get("reasoning_content", "").split(), "</think>"]
            tokens += m["content"].split()
            for call in m.get("tool_calls", ()):
                function = call["function"]
                tokens += ["<tool_call>", function["name"], *function["arguments"].values(), "</tool_call>"]
            tokens.append("<|im_end|>")
        if add_generation_prompt:
            tokens += ["<|im_start|>", "assistant", *(["<think>"] if enable_thinking else ["<think>", "</think>"])]
        return tokens


@pytest.mark.parametrize("trimmable", [False, True], ids=["arrays-cache", "kv-cache"])
def test_the_user_turn_after_a_tool_loop_reuses_the_cache(engine, backend, big, trimmable):
    backend.tokenizer, backend.trimmable = QwenLikeTokenizer(), trimmable
    load(engine, big)
    backend.replies.append(['<tool_call>{"name": "generate_image", "arguments": {"prompt": "a cat"}}</tool_call>'])
    run_chat(engine, big, params(user("draw a cat"), tools=TOOLS, cache_key="k"))
    after_user = list(engine._snapshot.tokens)
    # The tool result continues from the user turn's cache and leaves it as it was.
    loop = (
        user("draw a cat"),
        assistant("", reasoning_content="they want a cat",
                  tool_calls=(ToolCall("Ab3dE5gH9", "generate_image", {"prompt": "a cat"}),)),
        ChatMessage(role="tool", content="ok", tool_call_id="Ab3dE5gH9"),
    )  # fmt: skip
    backend.replies.append(["Here", " it", " is."])
    result, events = run_chat(engine, big, params(*loop, tools=TOOLS, cache_key="k"))
    assert events.of("prompt_progress")[-1]["total"] == result.prompt_tokens - len(after_user)
    assert engine._snapshot.tokens == after_user and engine._snapshot.cache.tokens == after_user
    # The next user message: the loop's reasoning is gone from the prompt, and the user turn's cache still starts it.
    backend.replies.append(["Darker."])
    after_loop = params(*loop, assistant("Here it is."), user("darker"), tools=TOOLS, cache_key="k")
    result, events = run_chat(engine, big, after_loop)
    assert events.of("prompt_progress")[-1]["total"] == result.prompt_tokens - len(after_user)
    assert engine._snapshot.tokens[: len(after_user)] == after_user


def test_a_reply_the_turn_after_cancel_still_reuses_the_cache(engine, backend, big):
    load(engine, big)
    cancel = threading.Event()
    backend.replies.append(["a", " b", " c"])
    backend.on_piece = lambda i: cancel.set() if i == 1 else None
    run_chat(engine, big, params(*transcript("hello"), cache_key="k"), cancel)
    backend.on_piece = None
    backend.replies.append(["ok"])
    run_chat(engine, big, params(*transcript("hello", "a", "go on"), cache_key="k"))
    assert backend.prefilled[-1][:3] == ["<|im_start|>", "assistant", "a"]


def test_unload_saves_the_cache_and_the_next_load_restores_it(engine, backend, big, tmp_path):
    load(engine, big)
    backend.replies.append(["Fine."])
    run_chat(engine, big, params(*transcript("how are you"), cache_key="chat-1:big"))
    engine.unload()
    saved = tmp_path / "prompt-cache" / "chat-1:big.safetensors"
    assert saved.is_file()
    metadata = json.loads(saved.read_text())["metadata"]  # written under a temporary name, then renamed
    assert json.loads(metadata["tokens"]) == ["<|im_start|>", "user", "how", "are", "you", "<|im_end|>"]
    assert (metadata["cache_key"], metadata["model"], metadata["path"]) == ("chat-1:big", BIG, big.path)
    assert engine._snapshot is None and backend.frees >= 1

    load(engine, big)
    backend.replies.append(["Bye."])
    run_chat(engine, big, params(*transcript("how are you", "Fine.", "bye"), cache_key="chat-1:big"))
    assert backend.prefilled[-1][:3] == ["<|im_start|>", "assistant", "Fine."]  # the saved part wasn't prefilled
    assert not saved.exists()  # read back once; the next unload writes it again


def test_a_saved_cache_from_another_model_folder_is_not_used(engine, backend, big, tmp_path):
    load(engine, big)
    backend.replies.append(["Fine."])
    run_chat(engine, big, params(*transcript("how are you"), cache_key="k"))
    engine.unload()
    moved = replace(big, path=str(Path(big.path).parent / "elsewhere"))
    Path(moved.path).mkdir()
    (Path(moved.path) / "config.json").write_text((Path(big.path) / "config.json").read_text())
    load(engine, moved)
    backend.replies.append(["Bye."])
    run_chat(engine, moved, params(*transcript("how are you", "Fine.", "bye"), cache_key="k"))
    assert backend.prefilled[-1][:3] == ["<|im_start|>", "user", "how"]


def test_a_broken_saved_cache_is_ignored_and_removed(engine, backend, big, tmp_path):
    folder = tmp_path / "prompt-cache"
    folder.mkdir()
    (folder / cache_file_name("k")).write_text("not a cache")
    load(engine, big)
    backend.replies.append(["ok"])
    result, _ = run_chat(engine, big, params(*transcript("hi"), cache_key="k"))
    assert result.finish_reason == "stop"
    assert not (folder / cache_file_name("k")).exists()


def test_unload_keeps_only_a_few_saved_caches(engine, backend, big, tmp_path):
    folder = tmp_path / "prompt-cache"
    folder.mkdir()
    for i in range(engine_mlxlm.MAX_SAVED_CACHES + 3):
        path = folder / f"old-{i}.safetensors"
        path.write_text("x")
        os.utime(path, (1_000_000 + i, 1_000_000 + i))
    load(engine, big)
    backend.replies.append(["ok"])
    run_chat(engine, big, params(*transcript("hi"), cache_key="new"))
    engine.unload()
    left = sorted(p.name for p in folder.iterdir())
    assert len(left) == engine_mlxlm.MAX_SAVED_CACHES
    assert "new.safetensors" in left and "old-0.safetensors" not in left


def test_a_save_removes_partial_files_left_by_a_worker_that_died(engine, backend, big):
    # A worker killed while it writes its cache (the app's SIGKILL after the unload timeout) leaves its hidden
    # `.<name>.<pid>.partial.safetensors`, which no later save writes over and the pruning never sees.
    dead = subprocess.Popen(["/usr/bin/true"])
    dead.wait()
    alive = subprocess.Popen(["/bin/sleep", "30"])
    try:
        folder = engine.cache_dir
        folder.mkdir(parents=True)
        left = folder / f".chat-1:phi-3.5-mini.{dead.pid}.partial.safetensors"  # a name with dots in it
        writing = folder / f".chat-2:big.{alive.pid}.partial.safetensors"  # another worker, still saving
        other = folder / ".chat-3:big.notapid.partial.safetensors"
        for path in (left, writing, other):
            path.write_text("half a cache")
        load(engine, big)
        backend.replies.append(["ok"])
        run_chat(engine, big, params(*transcript("hi"), cache_key="k"))
        engine.unload()
        assert not left.exists()
        assert writing.exists() and other.exists()
        assert (folder / "k.safetensors").is_file()
    finally:
        alive.kill()
        alive.wait()


def test_a_failed_save_never_fails_unload(engine, backend, big):
    load(engine, big)
    backend.replies.append(["ok"])
    run_chat(engine, big, params(*transcript("hi"), cache_key="k"))

    def disk_full(*args):
        raise OSError(28, "No space left on device")

    backend.save = disk_full
    engine.unload()
    assert engine._snapshot is None and backend.frees >= 1


def test_an_error_mid_reply_drops_the_kept_cache(engine, backend, big):
    load(engine, big)
    backend.replies.append(["a", " b"])

    def out_of_memory(i: int) -> None:
        if i == 1:
            raise RuntimeError("[metal::malloc] out of memory")

    backend.on_piece = out_of_memory
    with pytest.raises(RuntimeError):
        run_chat(engine, big, params(*transcript("hi"), cache_key="k"))
    assert engine._snapshot is None
    assert engine.classify_error(RuntimeError("[metal::malloc] Attempting to allocate 9 GB")) == ErrorCode.OOM
    assert engine.classify_error(MemoryError()) == ErrorCode.OOM
    assert engine.classify_error(ValueError("other")) is None


# The real mlx-lm, in a child process ---------------------------------------------------------------------------


def test_the_mlx_lm_api_the_engine_calls_exists():
    """Names and parameters checked against the installed mlx-lm 0.32.2 (RECON §17), so an upgrade that renames
    one fails here rather than on the user's first chat."""
    script = r"""
import inspect, json
import mlx_lm
from mlx_lm import sample_utils
from mlx_lm.generate import generation_stream, stream_generate, wired_limit
from mlx_lm.models import cache
from mlx_lm.utils import load
def params(f): return sorted(inspect.signature(f).parameters)
print(json.dumps({
    "version": mlx_lm.__version__,
    "load": params(load),
    "stream_generate": params(stream_generate),
    "make_sampler": params(sample_utils.make_sampler),
    "make_logits_processors": params(sample_utils.make_logits_processors),
    "cache": [n for n in ("make_prompt_cache", "save_prompt_cache", "load_prompt_cache", "can_trim_prompt_cache",
                          "trim_prompt_cache") if callable(getattr(cache, n, None))],
    "wired_limit": params(wired_limit),
    "stream": type(generation_stream).__name__,
}))
"""
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=True)
    api = json.loads(out.stdout.strip().splitlines()[-1])
    assert api["version"] == "0.32.2"
    assert {"path_or_hf_repo", "tokenizer_config", "lazy", "trust_remote_code"} <= set(api["load"])
    assert {"model", "tokenizer", "prompt", "max_tokens", "kwargs"} <= set(api["stream_generate"])
    assert {"temp", "top_p", "min_p", "top_k"} <= set(api["make_sampler"])
    assert {"repetition_penalty", "presence_penalty"} <= set(api["make_logits_processors"])
    assert len(api["cache"]) == 5
    assert {"model", "streams"} <= set(api["wired_limit"])


def test_the_chat_role_runs_the_mlxlm_engine_as_a_child_process(tmp_path):
    """`--role chat --engine mlxlm` starts, says hello, refuses a model that isn't installed and shuts down, without
    reading any weights."""
    from test_subprocess import Child

    child = Child("--role", "chat", "--engine", "mlxlm", "--models-dir", str(tmp_path))
    try:
        child.send({"id": "1", "cmd": "hello"})
        ready = child.wait_for("ready", "1", timeout=60)
        assert (ready["role"], ready["engine"], ready["mlx_lm"]) == ("chat", "mlxlm", "0.32.2")
        assert ready["mlx"] and ready["gpu_working_set_gb"] > 0 and "families" not in ready
        child.send({"id": "2", "cmd": "load", "model": SMALL})
        assert child.wait_for("error", "2")["code"] == "model_missing"
        child.send({"id": "3", "cmd": "stats"})
        assert child.wait_for("stats", "3")["model"] is None
        child.send({"id": "4", "cmd": "shutdown"})
        child.wait_for("bye", "4")
        assert child.finish(timeout=30) == 0
    finally:
        if child.proc.poll() is None:
            child.proc.kill()
            child.proc.wait()


# A tiny internlm2 folder with random weights (one layer, 16 dims): mlx-lm runs the type, transformers 5 doesn't
# know it, and config.json keeps the upstream `auto_map`, as MLX conversions of these models do.
REMOTE_CODE_FOLDER = r"""
import json, sys
from pathlib import Path
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models.internlm2 import Model, ModelArgs
from tokenizers import Tokenizer, models, pre_tokenizers

folder = Path(sys.argv[1])
folder.mkdir(parents=True)
words = ["<unk>", "<s>", "</s>", "hello", "world", "user", "assistant"]
config = {
    "model_type": "internlm2", "architectures": ["InternLM2ForCausalLM"],
    "auto_map": {"AutoConfig": "configuration_internlm2.InternLM2Config",
                 "AutoModelForCausalLM": "modeling_internlm2.InternLM2ForCausalLM"},
    "hidden_size": 16, "num_hidden_layers": 1, "intermediate_size": 32, "num_attention_heads": 2,
    "num_key_value_heads": 2, "rms_norm_eps": 1e-5, "vocab_size": len(words), "bias": False,
    "bos_token_id": 1, "eos_token_id": 2,
}
(folder / "config.json").write_text(json.dumps(config))
model = Model(ModelArgs.from_dict(config))
weights = dict(tree_flatten(model.parameters()))
mx.save_safetensors(str(folder / "model.safetensors"), weights, metadata={"format": "mlx"})
tokenizer = Tokenizer(models.WordLevel(vocab={w: i for i, w in enumerate(words)}, unk_token="<unk>"))
tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
tokenizer.save(str(folder / "tokenizer.json"))
(folder / "tokenizer_config.json").write_text(json.dumps({
    "tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "<unk>", "bos_token": "<s>", "eos_token": "</s>",
    "chat_template": "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}"
                     "{% if add_generation_prompt %}assistant {% endif %}",
}))
"""


def answers(child, wanted: set[tuple[str, str]], timeout: float) -> dict[tuple[str, str], dict]:
    """The child's events for each (event, id) in `wanted`, in whatever order they come."""
    found: dict[tuple[str, str], dict] = {}
    deadline = time.monotonic() + timeout
    while wanted - found.keys():
        try:
            message = json.loads(child.lines.get(timeout=max(0.01, deadline - time.monotonic())))
        except queue.Empty:
            raise AssertionError(f"no answer for {sorted(wanted - found.keys())}") from None
        if message["event"] == "error":
            raise AssertionError(f"the worker answered {message}")
        found[(message["event"], message["id"])] = message
    return found


@pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="needs mlx")
@pytest.mark.parametrize("busy", [False, True], ids=["quiet", "stats-during-load"])
def test_a_folder_whose_config_names_remote_code_loads_without_reading_stdin(tmp_path, monkeypatch, busy):
    """transformers asks on stdin whether to run a folder's own code ("[y/N]") when its config.json names an
    AutoConfig class for a model type it doesn't know, and the chat worker's stdin is the protocol: the question
    would eat the app's lines and hang the load. The tokenizer is read with remote code off, so it never asks."""
    from test_subprocess import Child

    home = tmp_path / "home"  # the engine's prompt-cache folder and transformers' cache, kept out of the real ones
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HF_HOME", str(home / "hf"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    models = tmp_path / "models"
    subprocess.run([sys.executable, "-c", REMOTE_CODE_FOLDER, str(models / "Tiny-InternLM2")],
                   capture_output=True, timeout=120, check=True)  # fmt: skip
    child = Child("--role", "chat", "--engine", "mlxlm", "--models-dir", str(models))
    try:
        child.send({"id": "1", "cmd": "hello"})
        child.wait_for("ready", "1", timeout=60)
        child.send({"id": "2", "cmd": "load", "model": "custom:Tiny-InternLM2"})
        stats = {("stats", f"s{i}") for i in range(1, 5)} if busy else set()
        for _, request_id in sorted(stats):
            child.send({"id": request_id, "cmd": "stats"})
        found = answers(child, {("loaded", "2"), *stats}, timeout=20)
        assert found[("loaded", "2")]["model"] == "custom:Tiny-InternLM2"
        child.send({"id": "3", "cmd": "stats"})
        assert child.wait_for("stats", "3")["model"] == "custom:Tiny-InternLM2"
        child.send({"id": "4", "cmd": "shutdown"})
        child.wait_for("bye", "4")
        assert child.finish(timeout=30) == 0
        deadline = time.monotonic() + 5
        while not child.stderr and time.monotonic() < deadline:  # the log, read to its end by the child's thread
            time.sleep(0.05)
        assert b"started with the mlxlm engine" in child.stderr and b"[y/N]" not in child.stderr
    finally:
        if child.proc.poll() is None:
            child.proc.kill()
            child.proc.wait()


def test_nothing_here_imported_mlx_lm():
    assert "mlx_lm" not in sys.modules
