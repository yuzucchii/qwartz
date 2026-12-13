"""The chat engine interface: what the chat worker's server needs from a language-model backend (mlx-lm or fake).

docs/PROTOCOL.md, "Chat worker", is the specification. The server checks the request against the loaded model
(`not_loaded`, `unsupported`) and the folder against the Mac (`registry.check_chat_load`) before the engine runs, and
it sends `loaded` and the terminal `chat_done` from what the engine returns. The engine streams everything in between
through a `ChatContext`.
"""

from __future__ import annotations

import math
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from qwartz.engine import Emit, JobContext
from qwartz.protocol import ChatParams, ErrorCode, encode_event
from qwartz.registry import ChatModelSpec

CHANNELS = ("reasoning", "answer")
FINISH_REASONS = ("stop", "length", "tool_calls", "cancelled")


@dataclass(frozen=True)
class ChatResult:
    """What a finished chat reports in `chat_done`. Speeds are tokens per second and `peak_memory` is in GB; each
    is None when there was nothing to measure."""

    finish_reason: str  # one of FINISH_REASONS
    prompt_tokens: int
    generation_tokens: int
    prompt_tps: float | None
    generation_tps: float | None
    peak_memory: float | None

    def __post_init__(self) -> None:
        if self.finish_reason not in FINISH_REASONS:
            raise ValueError(f"finish_reason must be one of {FINISH_REASONS}, got {self.finish_reason!r}")

    def event_fields(self) -> dict[str, Any]:
        """The `chat_done` fields. A measurement that isn't a finite number is sent as null (JSON has no NaN)."""
        return {
            "finish_reason": self.finish_reason,
            "prompt_tokens": int(self.prompt_tokens),
            "generation_tokens": int(self.generation_tokens),
            "prompt_tps": _measured(self.prompt_tps, 1),
            "generation_tps": _measured(self.generation_tps, 1),
            "peak_memory": _measured(self.peak_memory, 2),
        }


def _measured(value: float | None, digits: int) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


class ChatContext(JobContext):
    """Handed to the engine for one `chat`: streams its events and raises Cancelled when the app asks to stop.

    A chat carries at most one `tool_call` or `tool_call_error` (PROTOCOL.md: finish_reason), so a second one is a
    programming error. The context also notes what it has seen, so that the server can still close a chat whose
    engine let Cancelled escape: the prompt tokens are the largest `total` of `prompt_progress`, and the generation
    tokens the `chat_delta` count (one per streamed piece, so at most the real count)."""

    def __init__(self, request_id: str, emit: Emit, cancel: threading.Event):
        super().__init__(request_id, emit, cancel)
        self.prompt_tokens = 0
        self.deltas = 0
        self.tool_events = 0

    def prompt_progress(self, done: int, total: int) -> None:
        """Prefill progress in tokens; then raises Cancelled if the app asked to stop (mlx-lm calls this between
        prefill chunks, and an exception there aborts the prefill)."""
        self.prompt_tokens = max(self.prompt_tokens, total)
        self._emit(encode_event("prompt_progress", self.request_id, done=done, total=total))
        self.check_cancel()

    def delta(self, channel: str, text: str) -> None:
        """A piece of the reply on `channel` ("reasoning" or "answer"). An empty piece sends nothing."""
        if channel not in CHANNELS:
            raise ValueError(f"channel must be one of {CHANNELS}, got {channel!r}")
        if not text:
            return
        self.deltas += 1
        self._emit(encode_event("chat_delta", self.request_id, channel=channel, text=text))

    def tool_call(self, call_id: str, name: str, arguments: dict) -> None:
        """A tool call that parsed. `call_id` must be unique within the worker session."""
        self._one_tool_event()
        self._emit(encode_event("tool_call", self.request_id, call_id=call_id, name=name, arguments=arguments))

    def tool_call_error(self, raw: str, reason: str) -> None:
        """A tool call that didn't parse: the model's text from the start marker on, and the parser's message."""
        self._one_tool_event()
        self._emit(encode_event("tool_call_error", self.request_id, raw=raw, reason=reason))

    def _one_tool_event(self) -> None:
        if self.tool_events:
            raise RuntimeError("a chat carries at most one tool_call or tool_call_error; stop at the first")
        self.tool_events += 1


class ChatEngine(ABC):
    name: str

    @abstractmethod
    def info(self) -> dict:
        """Versions and machine facts for the `ready` event, `gpu_working_set_gb` among them (the server checks
        each model's `resident_gb` against it before `load`)."""

    @abstractmethod
    def load(self, spec: ChatModelSpec, ctx: JobContext) -> dict:
        """Read the model in `spec.path` (a complete local folder; never a repo id). The server has checked the
        folder (`registry.check_chat_load`) and unloaded any model first. Returns {"bits": int | None}."""

    @abstractmethod
    def unload(self) -> None:
        """Free the model's memory (saving its prompt cache first, where the engine keeps one). Must do nothing
        when no model is loaded."""

    @abstractmethod
    def chat(self, spec: ChatModelSpec, params: ChatParams, ctx: ChatContext) -> ChatResult:
        """Reply to `params.messages` with the loaded model `spec`, streaming through `ctx`. A prompt longer than
        `params.context_limit` raises ProtocolError(CONTEXT_FULL) with `prompt_tokens` and `limit` in `extra`,
        before any prefill. A cancel ends with a ChatResult whose finish_reason is "cancelled"."""

    @abstractmethod
    def memory(self) -> dict:
        """Backend memory figures in GB for the `stats` event. Called from the reader thread."""

    def classify_error(self, error: BaseException) -> ErrorCode | None:
        """Map a backend exception to an error code, or None for `internal`."""
        return ErrorCode.OOM if isinstance(error, MemoryError) else None
