"""The real chat engine: local MLX language models through mlx-lm 0.32.2 (docs/PROTOCOL.md: Chat worker). The API
facts behind each call, with their sources in mlx_lm/, are in RECON §17.

- **Load** gives `mlx_lm.load` an existing folder only, never a repo id (a missing path would make it download),
  after `registry.check_chat_load` has refused a `model_file` key and an unknown `model_type`. `lazy=False` reads
  the weights during `load`. The tokenizer is read with `trust_remote_code` off too: left unset, transformers asks
  "[y/N]" on stdin, which is the protocol, for a config whose `auto_map` names a class it doesn't know.
- **Prompt** is the model's own chat template with `enable_thinking` passed explicitly (mlx-lm turns thinking on
  when it is left out), `tools` only when there are some, and the generation prompt.
- **Prompt cache.** The engine keeps the cache of the last conversation, holding exactly the prompt up to the end
  of the last user message. That is where mlx-lm's server segments too: Qwen3.5's template drops the reasoning of the
  assistant turns before the last user message, so a tool loop's own turns (after it) are drawn differently once the
  next user message comes, and a request ending in a tool result reuses and keeps the user turn's cache. A Qwen3.5
  cache can't be trimmed (`ArraysCache`), so it is copied at that point, as mlx-lm's server does in `LRUPromptCache`;
  a cache that can be trimmed there (Phi's `KVCache`) is trimmed back to it after the reply instead, which costs no
  memory, and let go if the reply made it untrimmable (a `RotatingKVCache` whose window filled). A cancel during the
  prefill keeps what was read: the prefill stops only between whole chunks. The next request with the same
  `cache_key` whose prompt starts with those tokens prefills only the rest; anything else rebuilds the cache.
  `unload` saves it to `<cache_dir>/<cache_key>.safetensors` and the next `chat` with that key reads it back (once);
  each save first removes the partial files of workers that died while saving.
- **Generation** runs in two steps: a prefill of the transcript up to the snapshot point, the way `generate_step`
  prefills (2048-token chunks, `prompt_progress` and a cancel check after each), then `stream_generate` from there
  with the generation prompt. The penalties still see the prompt's last tokens before that point
  (`PENALTY_CONTEXT`), as they would in one `stream_generate` over the whole prompt. Every reply piece goes through `ChatTextRouter`; cancel is checked on every token, and
  the stream is closed at a cancel or at the end of the first tool call, which `tokenizer.tool_parser` reads.
- **Call ids** are 9 ASCII letters or digits, because Mistral's chat templates refuse any other id in the transcript
  the app sends back. The model's own id is kept when it has that shape; no id is handed out twice in a worker
  session, nor one the request's messages already hold (the app would have to add a suffix to it).
- **Memory.** A load that fails after mlx-lm read the weights, `unload` (even with nothing loaded) and the end of each
  chat return MLX's buffer cache to the OS, so the chat worker holds only the model and the kept prompt cache while
  an image job runs.

Everything that touches mlx or mlx-lm goes through `MlxLmBackend`, so the tests drive this engine with a fake one
and never import mlx-lm (it lowers RLIMIT_NOFILE for good at import, RECON §17).
"""

from __future__ import annotations

import copy
import gc
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import re
import secrets
import string
import subprocess
import time
import traceback
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import quote

from qwartz import registry
from qwartz.chat_engine import ChatContext, ChatEngine, ChatResult
from qwartz.chat_text import ChatTextRouter
from qwartz.engine import Cancelled, JobContext
from qwartz.protocol import ChatParams, ErrorCode, ProtocolError, SamplingParams
from qwartz.registry import ChatModelSpec, Sampling, saved_chat_bits

log = logging.getLogger("qwartz.mlxlm")

GB = 1e9
DEFAULT_CACHE_DIR = Path.home() / "Library" / "Caches" / "qwartz" / "prompt-cache"
PREFILL_STEP = 2048  # mlx-lm's prefill_step_size default (generate.py: generate_step)
# Prompt tokens before the generation step handed to the logits processors. mlx-lm's presence and repetition
# penalties look at the last 20 tokens, prompt included (sample_utils.py: make_logits_processors), and generation
# starts after the snapshot point, so without these a cached chat would be penalized differently from one without.
PENALTY_CONTEXT = 64
MAX_SAVED_CACHES = 4  # saved prompt caches kept in cache_dir; older ones are removed on each save
CACHE_FILE_FORMAT = "1"
OOM_MARKERS = ("malloc", "out of memory", "outofmemory", "insufficient memory", "resource limit")
# Tool call ids: Mistral's templates raise on any id that isn't 9 letters or digits ("Tool call IDs should be
# alphanumeric strings with length 9!"), in an assistant turn's tool_calls and in a tool message's tool_call_id.
CALL_ID_LENGTH = 9
CALL_ID_ALPHABET = string.ascii_letters + string.digits
CALL_ID_SHAPE = re.compile(rf"[A-Za-z0-9]{{{CALL_ID_LENGTH}}}")
# `.<cache file stem>.<pid>.partial.safetensors`: a save in progress, or one its worker died during.
PARTIAL_SUFFIX = ".partial.safetensors"


def _sample_utils() -> Any:
    """mlx_lm.sample_utils, imported only when a sampler is made (the tests replace this)."""
    from mlx_lm import sample_utils

    return sample_utils


# Pure helpers ---------------------------------------------------------------------------------------------------


def build_template_messages(params: ChatParams) -> list[dict]:
    """The transcript in the form chat templates read. Past tool calls become `[{"type": "function", "id", "function":
    {"name", "arguments": <object>}}]` (Qwen's template renders a call in its trained form only when `arguments` is an
    object); `reasoning_content` passes through; `content` is never null (Phi's template fails on null)."""
    messages: list[dict] = []
    for message in params.messages:
        item: dict[str, Any] = {"role": message.role, "content": message.content if message.content is not None else ""}
        if message.reasoning_content is not None:
            item["reasoning_content"] = message.reasoning_content
        if message.tool_calls:
            item["tool_calls"] = [
                {"type": "function", "id": call.id, "function": {"name": call.name, "arguments": call.arguments}}
                for call in message.tool_calls
            ]
        if message.tool_call_id is not None:
            item["tool_call_id"] = message.tool_call_id
        messages.append(item)
    return messages


def resolve_sampling(sampling: SamplingParams | None, spec: ChatModelSpec, think: bool) -> Sampling:
    """The model's defaults for this `think` (thinking ones only on a model that thinks), with every setting the
    request gives taking their place."""
    base = spec.sampling_think if think and spec.thinking and spec.sampling_think is not None else spec.sampling_plain
    if sampling is None:
        return base
    names = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty")
    given = {name: getattr(sampling, name) for name in names if getattr(sampling, name) is not None}
    return Sampling(**{**{name: getattr(base, name) for name in names}, **given})


def make_sampling(
    sampling: SamplingParams | None, spec: ChatModelSpec, think: bool, *, vocab_size: int | None = None
) -> tuple[Any, list]:
    """(sampler, logits_processors) from mlx-lm for this request. Unset and "off" values reach mlx-lm as its own off
    values: temperature 0 is greedy; top_p 0 or 1, top_k 0 and min_p 0 are off (sample_utils.py: make_sampler); a
    presence penalty of 0 and a repetition penalty of 1 add no processor. A top_k past the vocabulary is off too, since
    mlx-lm raises on it at the first token."""
    s = resolve_sampling(sampling, spec, think)
    top_k = s.top_k or 0
    if vocab_size is not None and top_k >= vocab_size:
        top_k = 0
    utils = _sample_utils()
    sampler = utils.make_sampler(
        temp=float(s.temperature or 0.0),
        top_p=float(s.top_p if s.top_p is not None else 0.0),
        min_p=float(s.min_p or 0.0),
        top_k=int(top_k),
    )
    repetition = s.repetition_penalty if s.repetition_penalty not in (None, 1, 1.0) else None
    presence = s.presence_penalty if s.presence_penalty else None
    processors = utils.make_logits_processors(repetition_penalty=repetition, presence_penalty=presence)
    return sampler, list(processors)


def cache_file_name(cache_key: str) -> str:
    """`<cache_key>.safetensors` as one path component: "/" and any character outside `-_.:` and the letters and
    digits are %-quoted, a leading dot too (no hidden files), and a name too long for the disk becomes a hash."""
    name = quote(cache_key, safe="-_.:")
    if name.startswith("."):
        name = "%2E" + name[1:]
    if len(name) > 200:
        name = "sha256-" + hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
    return name + ".safetensors"


def _held_call_ids(params: ChatParams) -> set[str]:
    """The tool call ids the request's messages hold: past calls' `id` and tool results' `tool_call_id`."""
    ids = {call.id for message in params.messages for call in message.tool_calls}
    ids.update(message.tool_call_id for message in params.messages if message.tool_call_id)
    return ids


def _common_prefix(a: list, b: list) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


# The engine -----------------------------------------------------------------------------------------------------


@dataclass
class _Snapshot:
    """A prompt cache that holds exactly `tokens`, for the conversation `cache_key`. A `live` one is the cache the
    reply goes into, kept without a copy because it could be trimmed at the snapshot point: until `_keep` trims it
    back, it also holds the generation prompt and the reply."""

    cache_key: str
    tokens: list
    cache: Any
    live: bool = False


class _PromptProgress:
    """`prompt_progress` over both prefill steps: `done` counts from the start of the uncached part, never repeats
    and never goes back. Each call also checks cancel (ChatContext.prompt_progress)."""

    def __init__(self, ctx: ChatContext, total: int):
        self._ctx = ctx
        self.total = total
        self._last: int | None = None

    def __call__(self, done: int) -> None:
        done = max(0, min(int(done), self.total))
        if self._last is not None and done <= self._last:
            self._ctx.check_cancel()
            return
        self._last = done
        self._ctx.prompt_progress(done, self.total)


class MlxChatEngine(ChatEngine):
    name = "mlxlm"

    def __init__(self, cache_dir: Path = DEFAULT_CACHE_DIR, backend: Any = None):
        self.cache_dir = Path(cache_dir)
        self._backend = backend if backend is not None else MlxLmBackend()
        self._model: Any = None
        self._tokenizer: Any = None
        self._spec: ChatModelSpec | None = None
        self._snapshot: _Snapshot | None = None
        self._call_ids: set[str] = set()  # the call ids handed out in this worker session
        self._info: dict | None = None

    # Facts -------------------------------------------------------------------------------------------------

    def info(self) -> dict:
        if self._info is None:
            self._info = {"engine": self.name, **self._backend.info()}
        return dict(self._info)

    def memory(self) -> dict:
        return self._backend.memory()

    def classify_error(self, error: BaseException) -> ErrorCode | None:
        text = str(error).lower()
        if isinstance(error, MemoryError) or any(marker in text for marker in OOM_MARKERS):
            return ErrorCode.OOM
        if isinstance(error, FileNotFoundError):
            return ErrorCode.MODEL_MISSING
        return None

    # Load and unload ---------------------------------------------------------------------------------------

    def load(self, spec: ChatModelSpec, ctx: JobContext) -> dict:
        self.unload()
        if spec.path is None or not Path(spec.path).is_dir():
            # mlx_lm.load downloads any path that doesn't exist, so it only ever gets a folder that does.
            raise ProtocolError(ErrorCode.MODEL_MISSING, f"{spec.label} isn't installed.", ctx.request_id)
        registry.check_chat_load(spec, None, ctx.request_id)  # before mlx-lm reads anything; the server checked size
        ctx.check_cancel()
        self._backend.reset_peak()
        started = time.monotonic()
        try:
            model, tokenizer = self._backend.load(spec.path)
            ctx.check_cancel()  # loading can't stop halfway: a cancel that came meanwhile frees the model now
        except BaseException as e:
            # mlx_lm.load reads every weight before the tokenizer (lazy=False), so a failure there, or a cancel, leaves
            # them to MLX's buffer cache. The traceback holds load's frame and the model in it until the server has
            # reported the error: clear those frames first, so the free returns the weights to the OS now.
            model = tokenizer = None
            traceback.clear_frames(e.__traceback__)
            self._backend.free()
            raise
        self._model, self._tokenizer, self._spec = model, tokenizer, spec
        log.info("loaded %s from %s in %.1f s", spec.key, spec.path, time.monotonic() - started)
        return {"bits": saved_chat_bits(Path(spec.path))}

    def unload(self) -> None:
        """Save the kept prompt cache, drop the model and free MLX's memory. The free runs with nothing loaded too:
        after a failed load the app believes no model is loaded, and its unload must still release what's left."""
        loaded = self._model is not None
        if loaded:
            self._save_snapshot()
        self._model = self._tokenizer = self._spec = None
        self._snapshot = None
        self._backend.free()
        if loaded:
            log.info("chat model unloaded; memory %s", self._backend.memory())

    # Chat --------------------------------------------------------------------------------------------------

    def chat(self, spec: ChatModelSpec, params: ChatParams, ctx: ChatContext) -> ChatResult:
        if self._model is None or self._spec is None or self._spec.key != spec.key:
            raise ProtocolError(ErrorCode.NOT_LOADED, f"{spec.label} isn't loaded; send load first.", ctx.request_id)
        model, tokenizer, backend = self._model, self._tokenizer, self._backend
        tools = list(params.tools) if params.tools else None
        if tools and not tokenizer.has_tool_calling:
            message = f"{spec.label} can't call tools; send this chat without tools."
            raise ProtocolError(ErrorCode.UNSUPPORTED, message, ctx.request_id)
        messages = build_template_messages(params)
        prompt = self._render(spec, messages, tools, params.think, True, ctx)
        if len(prompt) > params.context_limit:
            raise ProtocolError(
                ErrorCode.CONTEXT_FULL,
                f"This chat is longer than the model's context ({len(prompt)} of {params.context_limit} tokens).",
                ctx.request_id,
                extra={"prompt_tokens": len(prompt), "limit": params.context_limit},
            )
        sampler, processors = make_sampling(params.sampling, spec, params.think, vocab_size=_vocab_size(tokenizer))
        key = params.cache_key
        if key is not None:
            # The snapshot point: where the last user message ends, always leaving at least one token for the reply
            # step. A request ending in a tool result has the same point as the user turn before it, so it reuses
            # that turn's cache and keeps it: the loop's own turns are drawn differently after the next user message.
            last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=len(messages) - 1)
            transcript = self._render(spec, messages[: last_user + 1], tools, params.think, False, ctx)
            mark = min(_common_prefix(transcript, prompt), len(prompt) - 1)
            cache, start = self._reusable_cache(key, prompt, mark, spec)
        else:
            mark, cache, start = 0, None, 0
        if cache is None:
            cache = backend.new_cache(model)
        router = ChatTextRouter(
            start_in_reasoning=_opens_reasoning(tokenizer, prompt),
            tool_start=tokenizer.tool_call_start if tools else None,
            tool_end=tokenizer.tool_call_end if tools else None,
            think_start=tokenizer.think_start if tokenizer.has_thinking else None,
            think_end=tokenizer.think_end if tokenizer.has_thinking else None,
        )
        progress = _PromptProgress(ctx, len(prompt) - start)
        taken = _held_call_ids(params)
        filled = start  # the prompt tokens the cache holds while the engine's own prefill runs

        def prefilled(done: int) -> None:
            nonlocal filled
            filled = start + done  # a whole chunk is in the cache before it is reported
            progress(done)

        snapshot: _Snapshot | None = None
        finish = "stop"
        last: Any = None
        first_token_at: float | None = None
        backend.reset_peak()
        started = time.perf_counter()
        try:
            with backend.session(model):
                progress(0)
                if mark > start:
                    backend.prefill(model, cache, prompt[start:mark], prefilled)
                if key is not None and mark > 0:
                    live = backend.trimmable_cache(cache)
                    snapshot = _Snapshot(key, prompt[:mark], cache if live else backend.copy(cache), live=live)
                offset = mark - start
                stream = backend.generate(
                    model,
                    tokenizer,
                    prompt[mark:],
                    cache,
                    max_tokens=params.max_tokens,
                    sampler=sampler,
                    logits_processors=processors,
                    penalty_context=prompt[max(0, mark - PENALTY_CONTEXT) : mark],
                    on_progress=lambda done, _total: progress(offset + done),
                )
                try:
                    for response in stream:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        last = response
                        ctx.check_cancel()
                        for item in router.feed(response.text):
                            self._route(item, True, tools, taken, ctx)
                        if router.tool_complete:
                            finish = "tool_calls"
                            break
                        if response.finish_reason:
                            finish = response.finish_reason
                finally:
                    stream.close()
            if finish != "tool_calls":
                for item in router.finish():
                    if item[0] == "delta":
                        self._route(item, False, tools, taken, ctx)
                    elif finish == "stop":  # the reply ended inside a call: parse what there is
                        self._route(item, False, tools, taken, ctx)
                        finish = "tool_calls"
                    # with "length", a call cut off by max_tokens is dropped (PROTOCOL: finish_reason)
        except Cancelled:
            finish = "cancelled"
            if snapshot is None and key is not None and filled > 0:
                # Stopped during the prefill, between whole chunks: the cache holds exactly what was read, the
                # conversation's kept cache among it, so the same message sent again prefills only the rest.
                snapshot = _Snapshot(key, prompt[:filled], cache)
        except BaseException:
            snapshot = None  # the cache may be half-written
            raise
        finally:
            self._keep(snapshot)
            # mlx-lm clears MLX's buffer cache during a reply but not at its end: let go of the live cache (unless it
            # was kept) and the stream, then return what they held, so a loaded model costs only its weights and the
            # kept cache.
            cache = snapshot = stream = None
            backend.clear_cache()
        prefill_seconds = (first_token_at - started) if first_token_at is not None else None
        processed = len(prompt) - start
        return ChatResult(
            finish_reason=finish,
            prompt_tokens=len(prompt),
            generation_tokens=int(last.generation_tokens) if last is not None else 0,
            prompt_tps=processed / prefill_seconds if prefill_seconds else None,
            generation_tps=float(last.generation_tps) if last is not None else None,
            peak_memory=backend.peak_gb(),
        )

    def _render(self, spec: ChatModelSpec, messages: list[dict], tools: list | None, think: bool, generation: bool,
                ctx: ChatContext) -> list:  # fmt: skip
        """The prompt's tokens from the model's chat template, with or without the generation prompt."""
        try:
            tokens = self._tokenizer.apply_chat_template(
                messages, tools=tools, add_generation_prompt=generation, enable_thinking=think, tokenize=True
            )
        except Exception as e:  # the template is the model's code: a refusal there is about these messages
            log.warning("chat template failed", exc_info=True)
            message = f"{spec.label}'s chat template can't take these messages: {e}"
            raise ProtocolError(ErrorCode.BAD_REQUEST, message, ctx.request_id) from None
        return list(tokens)

    def _route(self, item: tuple, complete: bool, tools: list | None, taken: set[str], ctx: ChatContext) -> None:
        if item[0] == "delta":
            ctx.delta(item[1], item[2])
            return
        raw = item[1]
        call, reason = self._parse_tool_call(raw, complete, tools)
        if call is None:
            ctx.tool_call_error(raw, reason or "The tool call can't be read.")
            return
        name, arguments, written = call
        ctx.tool_call(self._call_id(written, taken), name, arguments)

    def _call_id(self, written: Any, taken: set[str]) -> str:
        """An id every template takes (`CALL_ID_SHAPE`): the one the model wrote when it has that shape, else a random
        one. Never one already handed out in this worker session or held by the request's messages (`taken`)."""
        used = self._call_ids | taken
        call_id = written if isinstance(written, str) and CALL_ID_SHAPE.fullmatch(written) else None
        while call_id is None or call_id in used:
            call_id = "".join(secrets.choice(CALL_ID_ALPHABET) for _ in range(CALL_ID_LENGTH))
        self._call_ids.add(call_id)
        return call_id

    def _parse_tool_call(
        self, raw: str, complete: bool, tools: list | None
    ) -> tuple[tuple[str, dict, Any] | None, str | None]:
        """(name, arguments, the id the model wrote or None) from the model's own parser, or None with the reason it
        couldn't be used."""
        start, end = self._tokenizer.tool_call_start or "", self._tokenizer.tool_call_end or ""
        body = raw[len(start) :] if raw.startswith(start) else raw
        if complete and end and body.endswith(end):
            body = body[: -len(end)]
        try:
            parsed = self._tokenizer.tool_parser(body, tools)
        except Exception as e:  # each parser raises its own kind (ValueError, JSONDecodeError, KeyError, …)
            return None, str(e) or type(e).__name__
        if isinstance(parsed, list):
            if len(parsed) > 1:
                log.warning("the model wrote %d calls in one tool call block; using the first", len(parsed))
            parsed = parsed[0] if parsed else None
        if not isinstance(parsed, dict):
            return None, "No function provided."
        name, arguments = parsed.get("name"), parsed.get("arguments")
        if not isinstance(name, str) or not name.strip():
            return None, "The call has no function name."
        if isinstance(arguments, str):  # some parsers hand back the arguments as JSON text
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                pass
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return None, "The call's arguments aren't a JSON object."
        try:
            # As the event will be written: UTF-8 JSON (a lone surrogate from a `\ud800` escape can't be), no NaN.
            json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as e:  # UnicodeEncodeError is a ValueError
            return None, f"The call can't be sent as JSON: {e}"
        return (name, arguments, parsed.get("id")), None

    # The prompt cache --------------------------------------------------------------------------------------

    def _reusable_cache(self, key: str, prompt: list, mark: int, spec: ChatModelSpec) -> tuple[Any, int]:
        """(cache, tokens it holds) to continue from, or (None, 0). The kept cache is used when it belongs to this
        conversation and its tokens start this prompt; after an unload it comes back from its file, once. Either way
        it is taken: a new one is kept at the end of this request."""
        snapshot = self._snapshot
        if snapshot is None or snapshot.cache_key != key:
            self._snapshot = None  # another conversation's: free it before reading this one's
            snapshot = self._restore_snapshot(key, spec)
        self._snapshot = None
        if snapshot is None:
            return None, 0
        n = len(snapshot.tokens)
        if n <= mark and prompt[:n] == snapshot.tokens:
            return snapshot.cache, n
        log.info("prompt cache for %s doesn't match this prompt; prefilling it all", key)
        return None, 0

    def _keep(self, snapshot: _Snapshot | None) -> None:
        """Keep the snapshot for the next request. A copy holds its tokens already. A live one was used for the reply
        itself, so it is trimmed back to the snapshot's tokens first. It is let go when it can no longer be trimmed (a
        `RotatingKVCache` is trimmable only while `offset < max_size`, and the reply can fill its window), when its
        length can't be read, or when the trim doesn't land exactly on the snapshot's tokens."""
        if snapshot is None:
            return
        backend = self._backend
        if snapshot.live:
            if not backend.trimmable_cache(snapshot.cache):
                log.info("the prompt cache can't be trimmed back after the reply; the next turn prefills it all")
                return
            held = backend.cache_tokens(snapshot.cache)
            extra = held - len(snapshot.tokens) if held is not None else -1
            if extra < 0:
                return
            if extra:
                backend.trim(snapshot.cache, extra)
            if backend.cache_tokens(snapshot.cache) != len(snapshot.tokens):
                return
        self._snapshot = snapshot

    def _cache_file(self, key: str) -> Path:
        return self.cache_dir / cache_file_name(key)

    def _save_snapshot(self) -> None:
        """Write the kept cache and its tokens to its file, atomically, then prune old files. The partial files of
        workers that died while saving go first, so their space is back before this one is written. A failure is
        logged: unload must go on and free the memory."""
        snapshot, spec = self._snapshot, self._spec
        if snapshot is None or spec is None:
            return
        try:
            self._remove_dead_partials()
        except Exception:
            log.warning("couldn't look for partial prompt-cache files", exc_info=True)
        path = self._cache_file(snapshot.cache_key)
        partial = path.with_name(f".{path.stem}.{os.getpid()}{PARTIAL_SUFFIX}")
        metadata = {
            "format": CACHE_FILE_FORMAT,
            "cache_key": snapshot.cache_key,
            "model": spec.key,
            "path": str(spec.path),
            "tokens": json.dumps(snapshot.tokens),
        }
        started = time.monotonic()
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._backend.save(str(partial), snapshot.cache, metadata)
            os.replace(partial, path)
            log.info("saved the prompt cache (%d tokens) in %.2f s", len(snapshot.tokens), time.monotonic() - started)
        except Exception:
            log.warning("couldn't save the prompt cache to %s", path, exc_info=True)
            partial.unlink(missing_ok=True)
            return
        self._prune_saved(keep=path)

    def _remove_dead_partials(self) -> None:
        """Remove the partial files whose worker is no longer running: a worker killed during its save (the app's
        SIGKILL after the unload timeout) leaves one, named with its pid, that no later save writes over and the
        pruning never sees. One whose pid is alive, this worker's own, or that isn't named that way stays."""
        for partial in self.cache_dir.glob(f".*{PARTIAL_SUFFIX}"):
            pid_text = partial.name[: -len(PARTIAL_SUFFIX)].rpartition(".")[2]
            if not (pid_text.isascii() and pid_text.isdigit() and len(pid_text) <= 9):  # pids are < 2**31
                continue
            pid = int(pid_text)
            if pid <= 0 or pid == os.getpid():  # 0 would signal this process group
                continue
            try:
                os.kill(pid, 0)
                continue  # alive
            except ProcessLookupError:
                pass
            except OSError:  # PermissionError: alive, under another user
                continue
            partial.unlink(missing_ok=True)
            log.info("removed %s, left by a worker that died while saving", partial.name)

    def _prune_saved(self, keep: Path) -> None:
        try:
            files = [p for p in self.cache_dir.glob("*.safetensors") if not p.name.startswith(".") and p != keep]
            files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            for old in files[MAX_SAVED_CACHES - 1 :]:
                old.unlink(missing_ok=True)
        except OSError:
            log.warning("couldn't prune saved prompt caches", exc_info=True)

    def _restore_snapshot(self, key: str, spec: ChatModelSpec) -> _Snapshot | None:
        """The saved cache for `key`, if its file was written for this model and folder. The file is removed either
        way: the next unload writes the conversation's cache again."""
        path = self._cache_file(key)
        if not path.is_file():
            return None
        try:
            cache, metadata = self._backend.restore(str(path))
            tokens = json.loads(metadata["tokens"])
            matches = (
                metadata.get("format") == CACHE_FILE_FORMAT
                and metadata.get("cache_key") == key
                and metadata.get("model") == spec.key
                and metadata.get("path") == str(spec.path)
                and isinstance(tokens, list)
            )
        except Exception:
            log.warning("couldn't read the saved prompt cache %s", path, exc_info=True)
            matches = False
        finally:
            path.unlink(missing_ok=True)
        if not matches:
            return None
        log.info("restored the prompt cache for %s (%d tokens)", key, len(tokens))
        return _Snapshot(key, tokens, cache)


def _opens_reasoning(tokenizer: Any, prompt: list) -> bool:
    """Whether the prompt leaves the reasoning open: its last think start comes after its last think end (Qwen's ends
    in `<think>\\n` with thinking on), so the reply starts on the reasoning channel. As mlx-lm's server decides it."""
    if not tokenizer.has_thinking:
        return False
    return tokenizer.rfind_think_start(prompt) > tokenizer.rfind_think_end(prompt)


def _vocab_size(tokenizer: Any) -> int | None:
    try:
        return len(tokenizer)
    except TypeError:
        return None


# mlx-lm ---------------------------------------------------------------------------------------------------------


class MlxLmBackend:
    """Everything the engine does with mlx and mlx-lm, imported on first use (RECON §17 has each call's source)."""

    def info(self) -> dict:
        import mlx.core as mx

        device = mx.device_info()
        return {
            "mlx": importlib.metadata.version("mlx"),
            "mlx_lm": importlib.metadata.version("mlx-lm"),
            "python": platform.python_version(),
            "chip": _sysctl("machdep.cpu.brand_string") or str(device.get("device_name", "")),
            "ram_gb": round(int(_sysctl("hw.memsize") or device["memory_size"]) / 1024**3),
            "gpu_working_set_gb": round(device["max_recommended_working_set_size"] / GB, 1),
        }

    def memory(self) -> dict:
        import mlx.core as mx

        return {
            "mlx_active_gb": round(mx.get_active_memory() / GB, 2),
            "mlx_cache_gb": round(mx.get_cache_memory() / GB, 2),
            "mlx_peak_gb": round(mx.get_peak_memory() / GB, 2),
        }

    def reset_peak(self) -> None:
        import mlx.core as mx

        mx.reset_peak_memory()

    def peak_gb(self) -> float:
        import mlx.core as mx

        return mx.get_peak_memory() / GB

    def load(self, path: str) -> tuple[Any, Any]:
        from mlx_lm import load

        # mlx-lm's trust_remote_code covers only `model_file`; the tokenizer gets its own. Left unset, transformers
        # asks on stdin (the protocol) for a config whose `auto_map` names a class it doesn't know.
        return load(path, tokenizer_config={"trust_remote_code": False}, lazy=False, trust_remote_code=False)

    def free(self) -> None:
        import mlx.core as mx

        gc.collect()
        mx.clear_cache()

    def clear_cache(self) -> None:
        """Return MLX's buffer cache to the OS (the arrays still referenced stay)."""
        import mlx.core as mx

        mx.clear_cache()

    def new_cache(self, model: Any) -> list:
        from mlx_lm.models.cache import make_prompt_cache

        return make_prompt_cache(model)

    def session(self, model: Any) -> AbstractContextManager:
        """The wired limit stream_generate sets, held over both prefill steps too."""
        from mlx_lm.generate import generation_stream, wired_limit

        return wired_limit(model, [generation_stream])

    def prefill(self, model: Any, cache: list, tokens: list, on_progress: Callable[[int], None]) -> None:
        """Run the tokens through the model into the cache, as generate_step's prefill does: in chunks on the
        generation stream, evaluating the cache's state after each and reporting the tokens done."""
        import mlx.core as mx
        from mlx_lm.generate import generation_stream

        prompt = mx.array(tokens)
        done = 0
        with mx.stream(generation_stream):
            while done < len(tokens):
                n = min(PREFILL_STEP, len(tokens) - done)
                model(prompt[done : done + n][None], cache=cache)
                mx.eval([c.state for c in cache])
                done += n
                mx.clear_cache()
                on_progress(done)

    def generate(self, model: Any, tokenizer: Any, tokens: list, cache: list, *, max_tokens: int, sampler: Any,
                 logits_processors: list, penalty_context: list,
                 on_progress: Callable[[int, int], None]) -> Iterator:  # fmt: skip
        """stream_generate from `tokens` on top of the cache. generate_step gives each logits processor the tokens it
        has run (`tokens`, then each new one), so the prompt tokens before them come first, from `penalty_context`."""
        import mlx.core as mx
        from mlx_lm.generate import stream_generate

        processors = list(logits_processors)
        if processors and penalty_context:
            before = mx.array(penalty_context)
            processors = [_after(before, processor) for processor in processors]
        return stream_generate(
            model,
            tokenizer,
            mx.array(tokens),
            max_tokens=max_tokens,
            sampler=sampler,
            logits_processors=processors or None,
            prompt_cache=cache,
            prompt_progress_callback=on_progress,
        )

    def trimmable_cache(self, cache: list) -> bool:
        from mlx_lm.models.cache import can_trim_prompt_cache

        return can_trim_prompt_cache(cache)

    def cache_tokens(self, cache: list) -> int | None:
        """The tokens a trimmable cache holds: every layer's offset, when they agree."""
        offsets = {getattr(c, "offset", None) for c in cache}
        if len(offsets) != 1:
            return None
        (offset,) = offsets
        return offset if isinstance(offset, int) else None

    def trim(self, cache: list, count: int) -> None:
        from mlx_lm.models.cache import trim_prompt_cache

        trim_prompt_cache(cache, count)

    def copy(self, cache: list) -> list:
        return copy.deepcopy(cache)

    def save(self, path: str, cache: list, metadata: dict[str, str]) -> None:
        from mlx_lm.models.cache import save_prompt_cache

        save_prompt_cache(path, cache, metadata)

    def restore(self, path: str) -> tuple[list, dict]:
        from mlx_lm.models.cache import load_prompt_cache

        return load_prompt_cache(path, return_metadata=True)


def _after(before: Any, processor: Callable) -> Callable:
    """A logits processor that sees `before` ahead of the tokens generate_step gives it."""
    import mlx.core as mx

    def process(tokens: Any, logits: Any) -> Any:
        return processor(mx.concatenate([before, tokens.astype(before.dtype)]), logits)

    return process


def _sysctl(name: str) -> str | None:
    try:
        return subprocess.run(["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
