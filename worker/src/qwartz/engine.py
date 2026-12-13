"""The engine interface: what the server needs from an image backend (mflux or fake)."""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable

from qwartz.protocol import EditParams, ErrorCode, GenerateParams, LoadParams, encode_event
from qwartz.registry import Checkpoint, ModelSpec

Emit = Callable[[bytes], None]

DOWNLOAD_PROGRESS_INTERVAL = 0.25  # seconds between download_progress events


class Cancelled(Exception):
    """Raised inside a job when the app cancels it. The model stays loaded."""

    def __init__(self, at_step: int | None = None):
        super().__init__("cancelled")
        self.at_step = at_step


@dataclass(frozen=True)
class JobResult:
    path: str
    metadata_path: str | None
    seconds: float
    seed: int
    width: int
    height: int
    peak_memory_gb: float | None


class JobContext:
    """Handed to the engine for one work item: emits progress and raises Cancelled when asked to stop."""

    def __init__(self, request_id: str, emit: Emit, cancel: threading.Event):
        self.request_id = request_id
        self._emit = emit
        self._cancel = cancel
        self._started = time.monotonic()
        self._last_download_emit = 0.0

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self._started

    def check_cancel(self, at_step: int | None = None) -> None:
        if self._cancel.is_set():
            raise Cancelled(at_step)

    def step(self, step: int, of: int, preview_path: str | None = None) -> None:
        """Call after each finished denoising step (1-based). Raises Cancelled if the app asked to stop."""
        self._emit(
            encode_event(
                "progress",
                self.request_id,
                step=step,
                of=of,
                elapsed=round(self.elapsed, 3),
                preview_path=preview_path,
            )
        )
        self.check_cancel(at_step=step)

    def download_progress(self, done: int, total: int) -> None:
        now = time.monotonic()
        if done >= total or now - self._last_download_emit >= DOWNLOAD_PROGRESS_INTERVAL:
            self._last_download_emit = now
            self._emit(encode_event("download_progress", self.request_id, bytes=done, total=total))
        self.check_cancel()


class Engine(ABC):
    name: str

    @abstractmethod
    def info(self) -> dict:
        """Versions and machine facts for the `ready` event."""

    @abstractmethod
    def is_cached(self, spec: ModelSpec, checkpoint: Checkpoint) -> bool:
        """Whether the weights are on disk. Called from the reader thread, so it must only read."""

    @abstractmethod
    def download(self, spec: ModelSpec, checkpoint: Checkpoint, ctx: JobContext) -> tuple[str, int]:
        """Fetch the weights; returns (local path, bytes on disk)."""

    @abstractmethod
    def load(self, spec: ModelSpec, checkpoint: Checkpoint, params: LoadParams, ctx: JobContext) -> dict:
        """Build the model, downloading first if needed. Returns extra fields for the `loaded` event."""

    @abstractmethod
    def unload(self) -> None: ...

    @abstractmethod
    def generate(self, spec: ModelSpec, params: GenerateParams, ctx: JobContext) -> JobResult: ...

    @abstractmethod
    def edit(self, spec: ModelSpec, params: EditParams, ctx: JobContext) -> JobResult: ...

    @abstractmethod
    def memory(self) -> dict:
        """Backend memory figures in GB for the `stats` event. Called from the reader thread."""

    def classify_error(self, error: BaseException) -> ErrorCode | None:
        """Map a backend exception to an error code, or None for `internal`."""
        return ErrorCode.OOM if isinstance(error, MemoryError) else None
