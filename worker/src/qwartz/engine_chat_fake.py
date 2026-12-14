"""Fake chat engine: speaks the chat worker's protocol without a language model (`--role chat --engine fake`).

Its replies are deterministic, and the app's tests rely on them (docs/PROTOCOL.md: Fake chat engine):
- a token is a whitespace-separated word of the messages' `content`; more than `context_limit` is `context_full`;
- the prefill sends two `prompt_progress` events, half and then all;
- with `think`, on a model that thinks, the reasoning "Thinking about it." comes first;
- with `tools`, when the last message is a user message: "badcall" in it gives a `tool_call_error`, else "draw" or
  "image" in it (in any case) gives a `generate_image` call with the message as its prompt (and a count of 2 with
  "twice" in it too); the turn then ends with `tool_calls`; with "nonstop" in the last user message, a request
  ending in a tool message gets the call again (a model that never stops calling, for the app's tool-limit tests);
- otherwise the answer is "Here is what I made: <the first 60 characters>" after a tool message, and else
  "You said: <the last user message>";
- each word is one `chat_delta` (a tool call counts as one token), `step_delay` seconds apart, with cancel
  checked between them; `max_tokens` cuts the reply with `length`, dropping a tool call it reaches.
"""

from __future__ import annotations

import platform
import re
import time
from pathlib import Path

from qwartz.chat_engine import ChatContext, ChatEngine, ChatResult
from qwartz.engine import Cancelled, JobContext
from qwartz.protocol import ChatParams, ErrorCode, ProtocolError
from qwartz.registry import ChatModelSpec, saved_chat_bits

REASONING = "Thinking about it."
TOOL_NAME = "generate_image"
BAD_CALL_RAW = "<tool_call>oops"
BAD_CALL_REASON = "No function provided."
RESULT_PREVIEW = 60  # characters of a tool result the answer repeats


class FakeChatEngine(ChatEngine):
    name = "fake"

    def __init__(self, step_delay: float = 0.02, working_set_gb: float = 12.7):
        self.step_delay = step_delay
        self.working_set_gb = working_set_gb
        self._loaded: ChatModelSpec | None = None
        self._calls = 0  # tool calls made in this worker session: call ids count from 1
        self._peak = 0.0

    def info(self) -> dict:
        return {
            "engine": self.name,
            "mlx": None,
            "mlx_lm": None,
            "python": platform.python_version(),
            "chip": "Fake Silicon",
            "ram_gb": 16,
            "gpu_working_set_gb": self.working_set_gb,
        }

    def load(self, spec: ChatModelSpec, ctx: JobContext) -> dict:
        self.unload()
        time.sleep(self.step_delay)  # reading the weights
        ctx.check_cancel()
        self._loaded = spec
        self._peak = max(self._peak, spec.resident_gb)
        return {"bits": saved_chat_bits(Path(spec.path)) if spec.path else None}

    def unload(self) -> None:
        if self._loaded is not None:
            time.sleep(self.step_delay)  # freeing a real model takes a moment
        self._loaded = None

    def memory(self) -> dict:
        spec = self._loaded
        return {
            "mlx_active_gb": round(spec.resident_gb, 2) if spec is not None else 0.0,
            "mlx_cache_gb": 0.1 if spec is not None else 0.0,
            "mlx_peak_gb": round(self._peak, 2),
        }

    def chat(self, spec: ChatModelSpec, params: ChatParams, ctx: ChatContext) -> ChatResult:
        prompt_tokens = sum(len(message.content.split()) for message in params.messages)
        limit = params.context_limit
        if prompt_tokens > limit:
            raise ProtocolError(
                ErrorCode.CONTEXT_FULL,
                f"This chat is longer than the model's context ({prompt_tokens} of {limit} tokens).",
                ctx.request_id,
                extra={"prompt_tokens": prompt_tokens, "limit": limit},
            )
        started = time.monotonic()
        prefill_seconds: float | None = None
        generated = 0
        finish = "stop"
        try:
            ctx.check_cancel()
            ctx.prompt_progress(prompt_tokens // 2, prompt_tokens)
            time.sleep(self.step_delay)
            ctx.prompt_progress(prompt_tokens, prompt_tokens)
            prefill_seconds = time.monotonic() - started
            for step in self._reply(spec, params):
                if generated >= params.max_tokens:
                    finish = "length"  # a tool call cut off here is dropped, with no tool_call_error
                    break
                time.sleep(self.step_delay)
                ctx.check_cancel()
                generated += 1
                kind = step[0]
                if kind == "delta":
                    ctx.delta(step[1], step[2])
                elif kind == "tool_call":
                    self._calls += 1
                    ctx.tool_call(f"call_{self._calls}", TOOL_NAME, step[1])
                    finish = "tool_calls"
                else:
                    ctx.tool_call_error(BAD_CALL_RAW, BAD_CALL_REASON)
                    finish = "tool_calls"
        except Cancelled:
            finish = "cancelled"
        generation_seconds = time.monotonic() - started - (prefill_seconds or 0.0)
        return ChatResult(
            finish_reason=finish,
            prompt_tokens=prompt_tokens,
            generation_tokens=generated,
            prompt_tps=prompt_tokens / prefill_seconds if prefill_seconds and prompt_tokens else None,
            generation_tps=generated / generation_seconds if generated and generation_seconds > 0 else None,
            peak_memory=round(self._peak, 2),
        )

    def _reply(self, spec: ChatModelSpec, params: ChatParams) -> list[tuple]:
        """The reply as steps of one token each: ("delta", channel, text), ("tool_call", arguments) or
        ("tool_call_error",). A tool step is always the last."""
        steps: list[tuple] = []
        if params.think and spec.thinking:  # `think` has no effect on a model without thinking
            steps += [("delta", "reasoning", word) for word in _words(REASONING)]
        last = params.messages[-1]
        if params.tools and last.role == "user":
            text = last.content.lower()
            if "badcall" in text:
                return [*steps, ("tool_call_error",)]
            if "draw" in text or "image" in text:
                count = {"count": 2} if "twice" in text else {}
                return [*steps, ("tool_call", {"prompt": last.content, **count})]
        said = next((m.content for m in reversed(params.messages) if m.role == "user"), "")
        if params.tools and last.role == "tool" and "nonstop" in said.lower():
            return [*steps, ("tool_call", {"prompt": said})]
        if last.role == "tool":
            answer = f"Here is what I made: {last.content[:RESULT_PREVIEW]}"
        else:
            answer = f"You said: {said}"
        return [*steps, *(("delta", "answer", word) for word in _words(answer))]


def _words(text: str) -> list[str]:
    """The text as words, each with the whitespace before it (and the last with any after it), so that the words
    joined are the text: "You said: a\\n b" is ["You", " said:", " a", "\\n b"]."""
    return re.findall(r"\s*\S+(?:\s+$)?", text)
