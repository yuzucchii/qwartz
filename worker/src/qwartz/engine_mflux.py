"""The real engine: mflux models on MLX. API choices and their sources are in docs/RECON.md.

One model object lives as long as it is loaded; `generate_image` runs many times on it. mflux's own
CLI memory helpers (CallbackManager / MemorySaver) are deliberately NOT used: they delete the text
encoder after each prompt, which would break the next one (RECON §8).
"""

from __future__ import annotations

import gc
import importlib.metadata
import logging
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx

from qwartz import compat, downloads
from qwartz.engine import Engine, JobContext, JobResult
from qwartz.protocol import EditParams, ErrorCode, GenerateParams, LoadParams, ProtocolError
from qwartz.registry import Checkpoint, ModelSpec

log = logging.getLogger("qwartz.mflux")

GB = 1e9
LOW_RAM_CACHE_LIMIT = 1_000_000_000  # what mflux's --low-ram uses (CallbackManager)
DEFAULT_IMAGE_STRENGTH = 0.4  # mflux.cli.defaults.defaults.IMAGE_STRENGTH
OOM_MARKERS = ("malloc", "out of memory", "outofmemory", "insufficient memory", "resource limit")


@dataclass(frozen=True)
class _Family:
    """How to build and drive one mflux model family."""

    model_class: Any
    weight_definition: Any
    small_text_encoder_definition: Any | None
    latent_creator: Any
    decode_in_float32: bool


def _families() -> dict[str, _Family]:
    # Imported here so `--engine fake` and the tests never pay for loading mflux.
    from mflux.models.qwen21.latent_creator.qwen_image21_latent_creator import QwenImage21LatentCreator
    from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit
    from mflux.models.qwen21.weights.qwen_image21_weight_definition import (
        QwenImage21NoTextEncoderWeightDefinition,
        QwenImage21WeightDefinition,
    )
    from mflux.models.z_image.latent_creator.z_image_latent_creator import ZImageLatentCreator
    from mflux.models.z_image.variants.z_image import ZImage
    from mflux.models.z_image.weights.z_image_weight_definition import ZImageWeightDefinition

    return {
        "z_image": _Family(ZImage, ZImageWeightDefinition, None, ZImageLatentCreator, decode_in_float32=False),
        # Qwen-Image-2.1 runs through the edit class for every request (RECON §5, §13): text-to-image,
        # image-to-image (one reference + strength), editing, masks, and RGBA output.
        "qwen21": _Family(
            QwenImage21Edit,
            QwenImage21WeightDefinition,
            QwenImage21NoTextEncoderWeightDefinition,
            QwenImage21LatentCreator,
            decode_in_float32=True,
        ),
    }


class _StepReporter:
    """mflux callback: reports each finished step to the running job, and stops it when cancelled."""

    def __init__(self, engine: MfluxEngine):
        self.engine = engine
        self.ctx: JobContext | None = None
        self.preview_every = 0
        self.output_path = ""

    def call_before_loop(self, seed, prompt, latents, config, **_ignored) -> None:
        if self.ctx is not None:
            self.ctx.check_cancel(at_step=config.init_time_step)

    def call_in_loop(self, t, seed, prompt, latents, config, time_steps) -> None:
        ctx = self.ctx
        if ctx is None:
            return
        # The loop evaluates the latents after its callbacks; evaluate now so step timing is real.
        mx.eval(latents)
        step, of = t + 1, config.num_inference_steps
        preview = None
        if self.preview_every and step % self.preview_every == 0 and step < of:
            preview = self.engine._write_preview(latents, config, seed, prompt, self.output_path, step)
        ctx.step(step, of, preview)  # raises Cancelled, which leaves generate_image between steps


class MfluxEngine(Engine):
    name = "mflux"

    def __init__(self):
        self._families = _families()
        self._model: Any = None
        self._spec: ModelSpec | None = None
        self._low_ram = False
        self._default_cache_limit: int | None = None
        self._reporter = _StepReporter(self)

    # Facts -------------------------------------------------------------------------------------

    def info(self) -> dict:
        device = mx.device_info()
        return {
            "engine": self.name,
            "mflux": importlib.metadata.version("mflux"),
            "mlx": importlib.metadata.version("mlx"),
            "python": platform.python_version(),
            "chip": _sysctl("machdep.cpu.brand_string") or str(device.get("device_name", "")),
            "ram_gb": round(int(_sysctl("hw.memsize") or device["memory_size"]) / 1024**3),
            "gpu_working_set_gb": round(device["max_recommended_working_set_size"] / GB, 1),
        }

    def memory(self) -> dict:
        return {
            "mlx_active_gb": round(mx.get_active_memory() / GB, 2),
            "mlx_cache_gb": round(mx.get_cache_memory() / GB, 2),
            "mlx_peak_gb": round(mx.get_peak_memory() / GB, 2),
        }

    def is_cached(self, spec: ModelSpec, checkpoint: Checkpoint) -> bool:
        if checkpoint.is_local:
            return Path(checkpoint.repo).is_dir()
        return downloads.is_complete(checkpoint.repo, checkpoint.revision)

    # Weights -----------------------------------------------------------------------------------

    def download(self, spec: ModelSpec, checkpoint: Checkpoint, ctx: JobContext) -> tuple[str, int]:
        path, size = self._fetch(spec, checkpoint, ctx, small_text_encoder=False)
        return str(path), size

    def _fetch(self, spec: ModelSpec, checkpoint: Checkpoint, ctx: JobContext, *, small_text_encoder: bool) -> tuple[Path, int]:
        if checkpoint.is_local:
            path = Path(checkpoint.repo)
            if not path.is_dir():
                raise ProtocolError(ErrorCode.MODEL_MISSING, f"Checkpoint folder not found: {path}")
            # Folders converted with newer tools may need their configs translated (RECON §15).
            return compat.prepare(path), 0
        family = self._family(spec)
        definition = family.weight_definition
        if small_text_encoder and family.small_text_encoder_definition is not None:
            definition = family.small_text_encoder_definition
        return downloads.fetch(
            checkpoint.repo, checkpoint.revision, definition.get_download_patterns(), ctx.download_progress, ctx.check_cancel
        )

    def load(self, spec: ModelSpec, checkpoint: Checkpoint, params: LoadParams, ctx: JobContext) -> dict:
        self.unload()
        family = self._family(spec)
        if params.small_text_encoder and family.small_text_encoder_definition is None:
            raise ProtocolError(ErrorCode.BAD_REQUEST, f"{spec.label} has no small text encoder option.", ctx.request_id)
        path, _ = self._fetch(spec, checkpoint, ctx, small_text_encoder=params.small_text_encoder)
        ctx.check_cancel()

        from mflux.models.common.config import ModelConfig

        kwargs: dict[str, Any] = {
            "quantize": params.quantize,
            "model_path": str(path),
            "model_config": getattr(ModelConfig, spec.mflux_config)(),
        }
        if params.compute_precision is not None:
            kwargs["compute_precision"] = {"float16": mx.float16, "bfloat16": mx.bfloat16}[params.compute_precision]
        if params.small_text_encoder:
            kwargs["small_text_encoder"] = True
        if params.loras:
            kwargs["lora_paths"] = [lora.path for lora in params.loras]
            kwargs["lora_scales"] = [lora.scale for lora in params.loras]
        log.info("constructing %s from %s", family.model_class.__name__, path)
        model = family.model_class(**kwargs)
        model.callbacks.register(self._reporter)
        self._apply_memory_policy(model, params.low_ram)
        self._model, self._spec, self._low_ram = model, spec, params.low_ram
        # Parameters stay lazy until the first job reads them (RECON §4), so memory grows then.
        return {"bits": getattr(model, "bits", None) or checkpoint.bits, "lazy": True}

    def unload(self) -> None:
        if self._model is None:
            return
        self._model = None
        self._spec = None
        gc.collect()
        mx.clear_cache()
        log.info("model unloaded; MLX active memory %.2f GB", mx.get_active_memory() / GB)

    def _apply_memory_policy(self, model: Any, low_ram: bool) -> None:
        from mflux.models.common.vae.tiling_config import TilingConfig

        if low_ram:
            previous = mx.set_cache_limit(LOW_RAM_CACHE_LIMIT)
            if self._default_cache_limit is None:
                self._default_cache_limit = previous
            if getattr(model, "tiling_config", None) is None and TilingConfig.may_tile_implicitly(model):
                model.tiling_config = TilingConfig()
        elif self._default_cache_limit is not None:
            mx.set_cache_limit(self._default_cache_limit)
        mx.clear_cache()

    # Jobs --------------------------------------------------------------------------------------

    def generate(self, spec: ModelSpec, p: GenerateParams, ctx: JobContext) -> JobResult:
        model = self._require(ctx)
        kwargs: dict[str, Any] = {
            "seed": p.seed,
            "prompt": p.prompt,
            # Always explicit: ZImage.generate_image defaults to 4 steps, not the model's 9.
            "num_inference_steps": p.steps or spec.default_steps,
            "width": p.width,
            "height": p.height,
        }
        strength = DEFAULT_IMAGE_STRENGTH if p.image_strength is None else p.image_strength
        if spec.family == "z_image":
            if p.init_image is not None:
                kwargs.update(image_path=p.init_image, image_strength=strength)
        elif spec.family == "qwen21":
            guidance = p.guidance if p.guidance is not None else 1.0
            kwargs.update(guidance=guidance, negative_prompt=_negative_prompt(guidance, p.negative_prompt))
            if p.init_image is not None:
                # Edit `strength` is the amount of change; image_strength is the influence (RECON §13).
                kwargs.update(image_paths=[p.init_image], strength=1.0 - strength)
        image = self._run(model, kwargs, ctx, p.preview_every, p.output_path)
        return self._save(image, p.output_path, p.seed, ctx)

    def edit(self, spec: ModelSpec, p: EditParams, ctx: JobContext) -> JobResult:
        model = self._require(ctx)
        guidance = p.guidance if p.guidance is not None else 1.0
        kwargs = {
            "seed": p.seed,
            "prompt": p.prompt,
            "num_inference_steps": p.steps or spec.default_steps,
            "width": p.width,
            "height": p.height,
            "guidance": guidance,
            "negative_prompt": _negative_prompt(guidance, p.negative_prompt),
            "image_paths": list(p.references),
            "output_resolution": p.output_resolution,
            "use_kv_cache": p.use_kv_cache,
            "mask_image": p.mask_path,
            "auto_mask": p.auto_mask,
            "strength": p.strength,
            "use_step_cache": p.use_step_cache,
            "enhance_prompt": p.enhance_prompt,
            "verify": p.verify,
            "verify_retries": p.verify_retries,
        }
        image = self._run(model, kwargs, ctx, p.preview_every, p.output_path)
        return self._save(image, p.output_path, p.seed, ctx)

    def _run(self, model: Any, kwargs: dict, ctx: JobContext, preview_every: int, output_path: str) -> Any:
        reporter = self._reporter
        reporter.ctx, reporter.preview_every, reporter.output_path = ctx, preview_every, output_path
        mx.reset_peak_memory()
        try:
            return model.generate_image(**kwargs)
        finally:
            reporter.ctx = None
            if self._low_ram:
                gc.collect()
                mx.clear_cache()

    def _save(self, image: Any, output_path: str, seed: int, ctx: JobContext) -> JobResult:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        # overwrite=True: otherwise mflux may rename the file when the path exists, and the app picks paths.
        image.save(path=out, export_json_metadata=True, overwrite=True)
        metadata = out.with_suffix(".metadata.json")
        width, height = image.image.size
        return JobResult(
            path=str(out),
            metadata_path=str(metadata) if metadata.is_file() else None,
            seconds=round(ctx.elapsed, 3),
            seed=seed,
            width=width,
            height=height,
            peak_memory_gb=round(mx.get_peak_memory() / GB, 2),
        )

    def _write_preview(self, latents: Any, config: Any, seed: int, prompt: str, output_path: str, step: int) -> str | None:
        """Decode the current latents the way the model decodes its final ones. Failure only costs the preview."""
        from mflux.models.common.vae.vae_util import VAEUtil
        from mflux.utils.image_util import ImageUtil

        try:
            family = self._family(self._spec)
            unpacked = family.latent_creator.unpack_latents(latents, config.height, config.width)
            if family.decode_in_float32:
                unpacked = unpacked.astype(mx.float32)
            decoded = VAEUtil.decode(vae=self._model.vae, latent=unpacked, tiling_config=self._model.tiling_config)
            picture = ImageUtil.to_image(
                decoded_latents=decoded, config=config, seed=seed, prompt=prompt,
                quantization=getattr(self._model, "bits", None), generation_time=0,
            ).image  # fmt: skip
            picture.thumbnail((max(1, config.width // 2), max(1, config.height // 2)))
            out = Path(output_path)
            path = out.with_name(f"{out.stem}_step{step}.png")
            path.parent.mkdir(parents=True, exist_ok=True)
            picture.save(path)
            return str(path)
        except Exception:
            log.warning("preview at step %d failed", step, exc_info=True)
            return None

    def classify_error(self, error: BaseException) -> ErrorCode | None:
        text = str(error).lower()
        if isinstance(error, MemoryError) or any(marker in text for marker in OOM_MARKERS):
            return ErrorCode.OOM
        if isinstance(error, FileNotFoundError):
            return ErrorCode.MODEL_MISSING
        return None

    def _require(self, ctx: JobContext) -> Any:
        if self._model is None:
            raise ProtocolError(ErrorCode.NOT_LOADED, "No model is loaded; send load first.", ctx.request_id)
        return self._model

    def _family(self, spec: ModelSpec | None) -> _Family:
        if spec is None or spec.family not in self._families:
            raise ProtocolError(ErrorCode.BAD_REQUEST, f"The mflux engine has no adapter for {spec.family if spec else None!r}.")
        return self._families[spec.family]


def _sysctl(name: str) -> str | None:
    try:
        return subprocess.run(["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _negative_prompt(guidance: float, negative_prompt: str | None) -> str | None:
    """Qwen-Image-2.1 refuses guidance above 1 without a negative prompt ("Provide negative_prompt (which may be empty)");
    mflux's CLI defaults it to "". At guidance 1 it is never encoded, so None keeps those runs and their metadata as
    before."""
    if negative_prompt is None and guidance > 1:
        return ""
    return negative_prompt
