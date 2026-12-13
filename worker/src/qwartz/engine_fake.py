"""Fake engine: speaks the real protocol, but draws gradient-and-noise PNGs instead of running a model.

Use it for tests and for UI work without loading 5-10 GB of weights (`python -m qwartz --engine fake`).
Images are deterministic for a given seed and size.
"""

from __future__ import annotations

import json
import math
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from qwartz.engine import Engine, JobContext, JobResult
from qwartz.protocol import EditParams, GenerateParams, LoadParams
from qwartz.registry import Checkpoint, ModelSpec

FAKE_DOWNLOAD_CHUNKS = 20
PREVIEW_DIVISOR = 4


class FakeEngine(Engine):
    name = "fake"

    def __init__(self, step_delay: float = 0.05, noisy: bool = False):
        self.step_delay = step_delay
        self.noisy = noisy  # write junk to stdout during jobs, to prove the protocol stream is protected
        self._downloaded: set[str] = set()
        self._loaded: tuple[ModelSpec, Checkpoint] | None = None

    def info(self) -> dict:
        return {
            "engine": self.name,
            "mflux": None,
            "mlx": None,
            "python": platform.python_version(),
            "chip": "Fake Silicon",
            "ram_gb": 16,
            "gpu_working_set_gb": 12.0,
        }

    def is_cached(self, spec: ModelSpec, checkpoint: Checkpoint) -> bool:
        return checkpoint.is_local or checkpoint.repo in self._downloaded

    def download(self, spec: ModelSpec, checkpoint: Checkpoint, ctx: JobContext) -> tuple[str, int]:
        total = checkpoint.size_bytes or 1_000_000_000
        if not self.is_cached(spec, checkpoint):
            for chunk in range(1, FAKE_DOWNLOAD_CHUNKS + 1):
                time.sleep(self.step_delay / 4)
                ctx.download_progress(total * chunk // FAKE_DOWNLOAD_CHUNKS, total)
            self._downloaded.add(checkpoint.repo)
        return f"/fake/huggingface/hub/{checkpoint.repo}", total

    def load(self, spec: ModelSpec, checkpoint: Checkpoint, params: LoadParams, ctx: JobContext) -> dict:
        self.unload()
        if not self.is_cached(spec, checkpoint):
            self.download(spec, checkpoint, ctx)
        time.sleep(self.step_delay)
        ctx.check_cancel()
        self._loaded = (spec, checkpoint)
        return {"bits": checkpoint.bits or params.quantize, "lazy": False}

    def unload(self) -> None:
        # Freeing a real model takes a moment; the app must not send work while it runs.
        if self._loaded is not None:
            time.sleep(self.step_delay)
        self._loaded = None

    def generate(self, spec: ModelSpec, p: GenerateParams, ctx: JobContext) -> JobResult:
        steps = p.steps or spec.default_steps
        self._run_steps(steps, p.width, p.height, p.seed, p.output_path, p.preview_every, ctx)
        image = _render(p.width, p.height, p.seed, rgba=spec.rgba)
        if p.init_image is not None:
            strength = 0.4 if p.image_strength is None else p.image_strength
            image = _blend_with(image, p.init_image, strength)
        settings = {"mode": "generate", **_public(p)}
        return self._save(spec, image, p.output_path, p.seed, settings, ctx)

    def edit(self, spec: ModelSpec, p: EditParams, ctx: JobContext) -> JobResult:
        if p.width is not None and p.height is not None:
            width, height = p.width, p.height
        else:
            width, height = _size_from_reference(p.references[-1], p.output_resolution, spec.size_multiple)
        steps = p.steps or spec.default_steps
        self._run_steps(steps, width, height, p.seed, p.output_path, p.preview_every, ctx)
        image = _blend_with(_render(width, height, p.seed, rgba=spec.rgba), p.references[0], 1.0 - p.strength)
        settings = {"mode": "edit", **_public(p), "references": list(p.references)}
        return self._save(spec, image, p.output_path, p.seed, settings, ctx)

    def memory(self) -> dict:
        loaded = self._loaded is not None
        return {"mlx_active_gb": 5.2 if loaded else 0.0, "mlx_cache_gb": 0.3 if loaded else 0.0, "mlx_peak_gb": 6.1}

    def _run_steps(
        self, steps: int, width: int, height: int, seed: int, output_path: str, preview_every: int, ctx: JobContext
    ) -> None:
        ctx.check_cancel(at_step=0)
        for step in range(1, steps + 1):
            if self.noisy:
                print(f"fake engine: python print on step {step}")
                os.write(1, f"fake engine: raw fd-1 write on step {step}\n".encode())
            time.sleep(self.step_delay)
            preview = None
            if preview_every and step % preview_every == 0 and step < steps:
                preview = _preview_path(output_path, step)
                small = _render(max(1, width // PREVIEW_DIVISOR), max(1, height // PREVIEW_DIVISOR), seed, rgba=False)
                Path(preview).parent.mkdir(parents=True, exist_ok=True)
                _noisy_towards(small, 1.0 - step / steps, seed + step).save(preview)
            ctx.step(step, steps, preview)

    def _save(
        self, spec: ModelSpec, image: Image.Image, output_path: str, seed: int, settings: dict, ctx: JobContext
    ) -> JobResult:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        image.save(out)
        metadata_path = out.with_suffix(".metadata.json")
        metadata = {
            "engine": self.name,
            "model": spec.key,
            "checkpoint": self._loaded[1].repo if self._loaded else None,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **settings,
        }
        metadata_path.write_text(json.dumps(metadata, indent=2))
        return JobResult(
            path=str(out),
            metadata_path=str(metadata_path),
            seconds=round(ctx.elapsed, 3),
            seed=seed,
            width=image.width,
            height=image.height,
            peak_memory_gb=self.memory()["mlx_peak_gb"],
        )


def _public(params: object) -> dict:
    return {k: v for k, v in vars(params).items() if k not in ("output_path", "references")}


def _render(width: int, height: int, seed: int, *, rgba: bool) -> Image.Image:
    rng = np.random.default_rng(seed)
    start, end = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
    y, x = np.mgrid[0:height, 0:width]
    t = (x / max(width - 1, 1) + y / max(height - 1, 1)) / 2
    pixels = start * (1 - t[..., None]) + end * t[..., None] + rng.normal(0, 10, (height, width, 3))
    rgb = np.clip(pixels, 0, 255).astype(np.uint8)
    if not rgba:
        return Image.fromarray(rgb, "RGB")
    radius = np.hypot(x / max(width - 1, 1) - 0.5, y / max(height - 1, 1) - 0.5)
    alpha = np.clip(255 * (1.4 - 2 * radius), 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([rgb, alpha]), "RGBA")


def _noisy_towards(image: Image.Image, noise_level: float, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    pixels = np.asarray(image, dtype=np.float32)
    noise = rng.uniform(0, 255, pixels.shape)
    mixed = pixels * (1 - noise_level) + noise * noise_level
    return Image.fromarray(np.clip(mixed, 0, 255).astype(np.uint8), image.mode)


def _blend_with(image: Image.Image, other_path: str, weight: float) -> Image.Image:
    with Image.open(other_path) as other:
        other = other.convert(image.mode).resize(image.size)
        return Image.blend(image, other, max(0.0, min(1.0, weight)))


def _size_from_reference(path: str, resolution: int, multiple: int) -> tuple[int, int]:
    with Image.open(path) as reference:
        aspect = reference.width / reference.height
    width = math.sqrt(resolution * resolution * aspect)
    height = width / aspect
    return (
        max(multiple, round(width / multiple) * multiple),
        max(multiple, round(height / multiple) * multiple),
    )


def _preview_path(output_path: str, step: int) -> str:
    out = Path(output_path)
    return str(out.with_name(f"{out.stem}_step{step}.png"))
