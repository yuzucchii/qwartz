"""Request loop: a reader thread for stdin, one work item at a time on the calling (main) thread.

The reader answers hello, models, stats and cancel at once, even while a job runs. Work commands go
through a queue to the main thread; a second one while the first is running gets `busy`, because the
app owns the job queue (docs/PROTOCOL.md).
"""

from __future__ import annotations

import logging
import os
import queue
import threading
from pathlib import Path
from typing import BinaryIO

from qwartz import registry
from qwartz.engine import Cancelled, Engine, JobContext
from qwartz.protocol import (
    PROTOCOL_VERSION,
    WORK_COMMANDS,
    CancelParams,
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
from qwartz.registry import ModelSpec

log = logging.getLogger("qwartz.server")

_EOF = object()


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
    def __init__(self, engine: Engine, input_stream: BinaryIO, emit: Emitter, models_dir: Path | None = None):
        self.engine = engine
        self.models_dir = models_dir  # the custom models folder, scanned on every `models` (None: no scanning)
        self._input = input_stream
        self._emit = emit
        self._work: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._active_id: str | None = None  # the accepted work item, from acceptance until it finishes
        self._cancel = threading.Event()
        self._loaded: tuple[ModelSpec, str] | None = None  # (spec, checkpoint repo or path)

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
            if request.cmd == "shutdown":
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
        try:
            request = decode_request(raw)
            params = parse_params(request)
        except ProtocolError as e:
            self._emit(error_event(e.code, e.message, e.request_id))
            return
        try:
            if request.cmd == "shutdown":
                with self._lock:
                    self._cancel.set()
                self._work.put((request, None))
            elif request.cmd in WORK_COMMANDS:
                self._accept_work(request, params)
            else:
                self._answer_now(request, params)
        except ProtocolError as e:
            self._emit(error_event(e.code, e.message, request.id))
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
            self._emit(
                encode_event(
                    "ready",
                    request.id,
                    protocol=PROTOCOL_VERSION,
                    pid=os.getpid(),
                    families=sorted({spec.family for spec in registry.MODELS.values()}),
                    **self.engine.info(),
                    models_dir=str(self.models_dir) if self.models_dir is not None else None,
                )
            )
        elif request.cmd == "models":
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

    def _run_work(self, request: Request, params: object) -> None:
        ctx = JobContext(request.id, self._emit, self._cancel)
        try:
            if request.cmd == "download":
                terminal = self._download(params, ctx)
            elif request.cmd == "load":
                terminal = self._load(params, ctx)
            elif request.cmd == "unload":
                self.engine.unload()
                self._loaded = None
                terminal = encode_event("unloaded", request.id)
            else:  # generate, edit
                terminal = self._job(params, ctx)
        except Cancelled as c:
            terminal = encode_event("cancelled", request.id, at_step=c.at_step)
        except ProtocolError as e:
            terminal = error_event(e.code, e.message, request.id)
        except Exception as e:  # the engine failed: report it, keep serving
            code = self.engine.classify_error(e) or ErrorCode.INTERNAL
            log.exception("%s %s failed (%s)", request.cmd, request.id, code)
            terminal = error_event(code, f"{type(e).__name__}: {e}", request.id)
        # The app sends its next job as soon as it reads the terminal event, so the worker must
        # accept work again before that event goes out.
        self._release(request.id)
        self._emit(terminal)
        if request.cmd in ("load", "unload", "generate", "edit"):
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

    def _safe_unload(self) -> None:
        try:
            self.engine.unload()
        except Exception:
            log.exception("unload during shutdown failed")
