"""Request loop: a reader thread for stdin, one work item at a time on the calling (main) thread.

One framework serves both worker roles (docs/PROTOCOL.md): `image` (mflux) and `chat` (mlx-lm). Each role has
its own command table (`protocol.ROLE_COMMANDS`). The reader answers the role's immediate commands (hello,
stats, cancel, and models for images) at once, even while a job runs. Work commands go through a queue to the
main thread; a second one while the first is running gets `busy`, because the app owns the job queue. A command
from the other role's table gets `unknown_command`. The chat role's work is `load`, `unload` and `chat`; a chat
ends with `chat_done`, also when it is cancelled, which the server sends from the engine's `ChatResult`.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
from pathlib import Path
from typing import BinaryIO, Callable

from qwartz import registry
from qwartz.chat_engine import ChatContext, ChatEngine, ChatResult
from qwartz.engine import Cancelled, Engine, JobContext
from qwartz.protocol import (
    PROTOCOL_VERSION,
    ROLE_COMMANDS,
    SHUTDOWN,
    CancelParams,
    ChatLoadParams,
    ChatParams,
    DownloadParams,
    EditParams,
    ErrorCode,
    GenerateParams,
    LoadParams,
    ProtocolError,
    Request,
    decode_request,
    encode_event,
    error_event,
    parse_params,
)
from qwartz.registry import ChatModelSpec, ModelSpec

log = logging.getLogger("qwartz.server")

_EOF = object()

# The work commands after which the worker sends an unsolicited `stats`, whether they succeeded or not.
_STATS_AFTER = {
    "image": frozenset({"load", "unload", "generate", "edit"}),
    "chat": frozenset({"load", "unload", "chat"}),
}

WorkHandler = Callable[[object, JobContext], bytes]  # (params, ctx) -> the terminal event


def _error(e: ProtocolError, request_id: str | None) -> bytes:
    return error_event(e.code, e.message, request_id, **e.extra)


class Emitter:
    """Thread-safe writer for protocol lines. Stops writing once the app has closed the pipe."""

    def __init__(self, stream: BinaryIO):
        self._stream = stream
        self._lock = threading.Lock()
        self.broken = False

    def __call__(self, data: bytes) -> None:
        with self._lock:
            if self.broken:
                return
            try:
                self._stream.write(data)
                self._stream.flush()
            except (BrokenPipeError, OSError, ValueError):
                self.broken = True
                log.warning("protocol stream closed; dropping further events")


class Server:
    def __init__(
        self,
        engine: Engine | ChatEngine,
        input_stream: BinaryIO,
        emit: Emitter,
        models_dir: Path | None = None,
        role: str = "image",
    ):
        if role not in ROLE_COMMANDS:
            raise ValueError(f"unknown worker role {role!r}; expected one of {sorted(ROLE_COMMANDS)}")
        self.engine = engine  # the image role's Engine, or the chat role's ChatEngine
        self.role = role
        # The models folder: scanned on every image `models` and every chat `load` (None: no scanning).
        self.models_dir = models_dir
        self._work_commands = ROLE_COMMANDS[role][1]
        self._handlers = self._work_handlers()
        assert set(self._handlers) == self._work_commands, "every work command needs a handler"
        self._input = input_stream
        self._emit = emit
        self._work: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._active_id: str | None = None  # the accepted work item, from acceptance until it finishes
        self._cancel = threading.Event()
        # (spec, checkpoint repo or path; a chat model's folder), for `stats` and the chat role's `chat`.
        self._loaded: tuple[ModelSpec | ChatModelSpec, str] | None = None

    # Lifecycle ----------------------------------------------------------------------------------

    def run(self) -> int:
        reader = threading.Thread(target=self._read_loop, name="qwartz-reader", daemon=True)
        reader.start()
        while True:
            item = self._work.get()
            if item is _EOF:
                log.info("stdin closed; shutting down")
                break
            request, params = item
            if request.cmd == SHUTDOWN:
                self._emit(encode_event("bye", request.id))
                break
            try:
                self._run_work(request, params)
            finally:
                self._release(request.id)  # normally done already, just before the terminal event
        self._safe_unload()
        return 0

    def _read_loop(self) -> None:
        try:
            for raw in iter(self._input.readline, b""):
                if raw.strip():
                    self._handle_line(raw)
        except Exception:  # never let the reader die silently
            log.exception("reader thread failed")
        finally:
            with self._lock:
                self._cancel.set()
            self._work.put(_EOF)

    def _handle_line(self, raw: bytes) -> None:
        request: Request | None = None
        try:
            request = decode_request(raw, self.role)
            params = parse_params(request, self.role)
        except ProtocolError as e:
            self._emit(_error(e, e.request_id))
            return
        except Exception as e:  # a parser bug: answer it, never end the reader thread
            log.exception("failed to parse a request")
            self._emit(error_event(ErrorCode.INTERNAL, f"{type(e).__name__}: {e}", request and request.id))
            return
        try:
            if request.cmd == SHUTDOWN:
                with self._lock:
                    self._cancel.set()
                self._work.put((request, None))
            elif request.cmd in self._work_commands:
                self._accept_work(request, params)
            else:
                self._answer_now(request, params)
        except ProtocolError as e:
            self._emit(_error(e, request.id))
        except Exception as e:
            log.exception("failed to handle %s", request.cmd)
            self._emit(error_event(ErrorCode.INTERNAL, f"{type(e).__name__}: {e}", request.id))

    def _accept_work(self, request: Request, params: object) -> None:
        with self._lock:
            if self._active_id is not None:
                raise ProtocolError(
                    ErrorCode.BUSY, f"Busy with request {self._active_id!r}; send one job at a time.", request.id
                )
            self._active_id = request.id
            self._cancel = threading.Event()
        self._work.put((request, params))

    # Immediate commands (reader thread) ---------------------------------------------------------

    def _answer_models(self, request_id: str) -> None:
        try:
            custom, unusable = registry.scan_custom(self.models_dir)
            specs = [*registry.MODELS.values(), *custom]
            models = [spec.to_json(lambda c, s=spec: self.engine.is_cached(s, c)) for spec in specs]
            self._emit(encode_event("models", request_id, models=models, unusable=[u.to_json() for u in unusable]))
        except Exception as e:
            log.exception("models failed")
            self._emit(error_event(ErrorCode.INTERNAL, f"{type(e).__name__}: {e}", request_id))

    def _answer_now(self, request: Request, params: object) -> None:
        if request.cmd == "hello":
            role_fields: dict = {"role": self.role}
            if self.role == "image":
                role_fields["families"] = sorted({spec.family for spec in registry.MODELS.values()})
            self._emit(
                encode_event(
                    "ready",
                    request.id,
                    protocol=PROTOCOL_VERSION,
                    pid=os.getpid(),
                    **role_fields,
                    **self.engine.info(),
                    models_dir=str(self.models_dir) if self.models_dir is not None else None,
                )
            )
        elif request.cmd == "models":  # image role only: decode_request refuses it for chat
            # The custom folder may sit on a slow or sleeping drive: scan it off the reader thread so cancel
            # and stats are still answered right away.
            threading.Thread(target=self._answer_models, args=(request.id,), name="models", daemon=True).start()
        elif request.cmd == "stats":
            self._emit(self._stats_event(request.id))
        elif request.cmd == "cancel":
            assert isinstance(params, CancelParams)
            with self._lock:
                if params.target == self._active_id:
                    self._cancel.set()
                    log.info("cancel requested for %s", params.target)

    def _stats_event(self, request_id: str | None) -> bytes:
        loaded = self._loaded
        return encode_event(
            "stats",
            request_id,
            model=loaded[0].key if loaded else None,
            checkpoint=loaded[1] if loaded else None,
            **self.engine.memory(),
        )

    # Work commands (main thread) ----------------------------------------------------------------

    def _work_handlers(self) -> dict[str, WorkHandler]:
        """The role's work commands and what runs each one."""
        if self.role == "image":
            return {
                "download": self._download,
                "load": self._load,
                "unload": self._unload,
                "generate": self._job,
                "edit": self._job,
            }
        return {"load": self._chat_load, "unload": self._unload, "chat": self._chat}

    def _run_work(self, request: Request, params: object) -> None:
        context = ChatContext if self.role == "chat" else JobContext
        ctx = context(request.id, self._emit, self._cancel)
        try:
            terminal = self._handlers[request.cmd](params, ctx)
        except Cancelled as c:
            terminal = encode_event("cancelled", request.id, at_step=c.at_step)
        except ProtocolError as e:
            terminal = _error(e, request.id)
        except Exception as e:  # the engine failed: report it, keep serving
            code = self.engine.classify_error(e) or ErrorCode.INTERNAL
            log.exception("%s %s failed (%s)", request.cmd, request.id, code)
            terminal = error_event(code, f"{type(e).__name__}: {e}", request.id)
        # The app sends its next job as soon as it reads the terminal event, so the worker must
        # accept work again before that event goes out.
        self._release(request.id)
        self._emit(terminal)
        if request.cmd in _STATS_AFTER[self.role]:
            self._emit(self._stats_event(None))

    def _release(self, request_id: str) -> None:
        with self._lock:
            if self._active_id == request_id:
                self._active_id = None

    def _download(self, params: object, ctx: JobContext) -> bytes:
        assert isinstance(params, DownloadParams)
        spec = registry.get_model(params.model, ctx.request_id, self.models_dir)
        checkpoint = spec.checkpoint_for(params.checkpoint)
        path, size = self.engine.download(spec, checkpoint, ctx)
        return encode_event("downloaded", ctx.request_id, model=spec.key, checkpoint=checkpoint.repo, path=path, bytes=size)

    def _unload(self, params: object, ctx: JobContext) -> bytes:
        self.engine.unload()
        self._loaded = None
        return encode_event("unloaded", ctx.request_id)

    def _load(self, params: object, ctx: JobContext) -> bytes:
        assert isinstance(params, LoadParams)
        spec = registry.get_model(params.model, ctx.request_id, self.models_dir)
        checkpoint = spec.checkpoint_for(params.checkpoint)
        if self._loaded is not None:
            self.engine.unload()
            self._loaded = None
        details = self.engine.load(spec, checkpoint, params, ctx)
        self._loaded = (spec, checkpoint.repo)
        return encode_event("loaded", ctx.request_id, model=spec.key, checkpoint=checkpoint.repo, **details)

    def _job(self, params: object, ctx: JobContext) -> bytes:
        if self._loaded is None:
            raise ProtocolError(ErrorCode.NOT_LOADED, "No model is loaded; send load first.", ctx.request_id)
        spec = self._loaded[0]
        if isinstance(params, GenerateParams):
            registry.check_generate(spec, params, ctx.request_id)
            result = self.engine.generate(spec, params, ctx)
        else:
            assert isinstance(params, EditParams)
            registry.check_edit(spec, params, ctx.request_id)
            result = self.engine.edit(spec, params, ctx)
        return encode_event(
            "done",
            ctx.request_id,
            path=result.path,
            metadata_path=result.metadata_path,
            seconds=result.seconds,
            seed=result.seed,
            width=result.width,
            height=result.height,
            peak_memory_gb=result.peak_memory_gb,
        )

    # The chat role's work (PROTOCOL.md: Chat worker) ------------------------------------------------------------

    def _chat_load(self, params: object, ctx: JobContext) -> bytes:
        """Scan the models folder again, check the folder and the memory before any weights are read, then
        replace the loaded model. A refused load leaves the loaded model as it was."""
        assert isinstance(params, ChatLoadParams)
        spec = registry.get_chat_model(params.model, ctx.request_id, self.models_dir)
        registry.check_chat_load(spec, self.engine.info().get("gpu_working_set_gb"), ctx.request_id)
        if self._loaded is not None:
            self.engine.unload()
            self._loaded = None
        details = self.engine.load(spec, ctx)
        self._loaded = (spec, spec.path)
        return encode_event(
            "loaded",
            ctx.request_id,
            model=spec.key,
            checkpoint=spec.path,
            bits=details.get("bits"),
            lazy=False,  # mlx-lm reads the weights during load
            context_limit=spec.context_limit,
        )

    def _chat(self, params: object, ctx: JobContext) -> bytes:
        """One chat turn. It always ends with `chat_done`, also when cancelled (`finish_reason: cancelled`), unless
        it is refused with an `error`."""
        assert isinstance(params, ChatParams) and isinstance(ctx, ChatContext)
        if self._loaded is None:
            raise ProtocolError(ErrorCode.NOT_LOADED, "No chat model is loaded; send load first.", ctx.request_id)
        spec = self._loaded[0]
        assert isinstance(spec, ChatModelSpec)
        if params.model != spec.key:
            message = f"{params.model!r} isn't loaded ({spec.key!r} is); send load first."
            raise ProtocolError(ErrorCode.NOT_LOADED, message, ctx.request_id)
        if params.tools and not spec.tools:
            message = f"{spec.label} can't call tools; send this chat without tools."
            raise ProtocolError(ErrorCode.UNSUPPORTED, message, ctx.request_id)
        try:
            result = self.engine.chat(spec, params, ctx)
        except Cancelled:
            # The engine should return a cancelled ChatResult with its own counts; this is what the context saw.
            result = ChatResult("cancelled", ctx.prompt_tokens, ctx.deltas, None, None, None)
        return encode_event("chat_done", ctx.request_id, **result.event_fields())

    def _safe_unload(self) -> None:
        try:
            self.engine.unload()
        except Exception:
            log.exception("unload during shutdown failed")
