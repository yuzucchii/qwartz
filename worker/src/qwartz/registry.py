"""The models Qwartz can run, and the rules every request for them must follow.

Both engines (mflux and fake) share this file, so a request the fake engine accepts is one the
real engine accepts too. Facts here come from docs/RECON.md (mflux 0.24.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from qwartz.protocol import EditParams, ErrorCode, GenerateParams, ProtocolError

MAX_STEPS = 200
RGBA_SUFFIXES = frozenset({".png", ".webp", ".tif", ".tiff"})


@dataclass(frozen=True)
class Checkpoint:
    """One set of weights for a model: a Hugging Face repo at a pinned revision, or a local folder."""

    repo: str
    revision: str | None
    bits: int | None  # quantization baked into the checkpoint; None for full precision or unknown
    size_bytes: int  # download size; 0 when unknown (custom checkpoints)
    custom: bool = False

    @property
    def is_local(self) -> bool:
        return self.repo.startswith("/")


@dataclass(frozen=True)
class ModelSpec:
    key: str
    family: str  # "z_image", "qwen21": selects the engine adapter
    label: str
    mflux_config: str  # name of the mflux ModelConfig factory, e.g. "z_image_turbo"
    default_steps: int
    min_steps: int
    guidance: bool  # False: the model runs without CFG and rejects guidance / negative prompts
    guidance_range: tuple[float, float] | None
    modes: frozenset[str]  # subset of {"txt2img", "img2img", "edit", "mask"}
    size_multiple: int
    min_size: int
    max_size: int
    max_references: int  # 0 when the model cannot edit
    rgba: bool  # output always carries an alpha channel
    checkpoints: tuple[Checkpoint, ...]  # the first one is the default

    def checkpoint_for(self, repo: str | None) -> Checkpoint:
        if repo is None:
            return self.checkpoints[0]
        for checkpoint in self.checkpoints:
            if checkpoint.repo == repo:
                return checkpoint
        # A custom checkpoint: a local mflux save or another Hugging Face repo of the same model.
        return Checkpoint(repo=repo, revision=None, bits=None, size_bytes=0, custom=True)

    def to_json(self, is_cached: Callable[[Checkpoint], bool]) -> dict:
        return {
            "key": self.key,
            "family": self.family,
            "label": self.label,
            "default_steps": self.default_steps,
            "min_steps": self.min_steps,
            "guidance": self.guidance,
            "guidance_range": list(self.guidance_range) if self.guidance_range else None,
            "modes": sorted(self.modes),
            "size_multiple": self.size_multiple,
            "min_size": self.min_size,
            "max_size": self.max_size,
            "max_references": self.max_references,
            "rgba": self.rgba,
            "checkpoints": [
                {
                    "repo": c.repo,
                    "revision": c.revision,
                    "bits": c.bits,
                    "bytes": c.size_bytes,
                    "cached": is_cached(c),
                }
                for c in self.checkpoints
            ],
        }


# Sizes and revisions: Hugging Face API, 2026-12-13. Only pre-quantized checkpoints are listed for now,
# because quantizing at load would first download the 32-33 GB originals (RECON §8).
MODELS: dict[str, ModelSpec] = {
    spec.key: spec
    for spec in (
        ModelSpec(
            key="z-image-turbo",
            family="z_image",
            label="Z-Image Turbo",
            mflux_config="z_image_turbo",
            default_steps=9,
            min_steps=1,
            guidance=False,
            guidance_range=None,
            modes=frozenset({"txt2img", "img2img"}),
            size_multiple=16,
            min_size=128,
            max_size=2048,
            max_references=0,
            rgba=False,
            checkpoints=(
                Checkpoint(
                    repo="mflux-community/z-image-turbo-mflux-q4",
                    revision="f427e257d8e6ffa03edd4d9ac554a05809da456c",
                    bits=4,
                    size_bytes=5_902_988_435,
                ),
            ),
        ),
        ModelSpec(
            key="qwen-image-2.1-turbo",
            family="qwen21",
            label="Qwen-Image-2.1 Turbo",
            mflux_config="qwen_image_21_turbo",
            default_steps=8,
            min_steps=2,
            guidance=False,
            guidance_range=None,
            modes=frozenset({"txt2img", "img2img", "edit", "mask"}),
            size_multiple=32,
            min_size=128,
            max_size=2048,
            max_references=10,
            rgba=True,
            checkpoints=(
                Checkpoint(
                    repo="mflux-community/qwen-image-2-1-turbo-mflux-q4",
                    revision="84970354375db04f65d3cd23ee7890ca11956e37",
                    bits=4,
                    size_bytes=9_963_448_387,
                ),
            ),
        ),
        ModelSpec(
            key="qwen-image-2.1",
            family="qwen21",
            label="Qwen-Image-2.1",
            mflux_config="qwen_image_21",
            default_steps=40,
            min_steps=2,
            guidance=True,
            guidance_range=(1.0, 20.0),
            modes=frozenset({"txt2img", "img2img", "edit", "mask"}),
            size_multiple=32,
            min_size=128,
            max_size=2048,
            max_references=10,
            rgba=True,
            checkpoints=(
                Checkpoint(
                    repo="mflux-community/qwen-image-2-1-mflux-q4",
                    revision="b6c0fc76350650482d13aea89b316c28cd487f7f",
                    bits=4,
                    size_bytes=10_638_928_735,
                ),
            ),
        ),
    )
}


def get_model(key: str, request_id: str | None = None) -> ModelSpec:
    try:
        return MODELS[key]
    except KeyError:
        known = ", ".join(sorted(MODELS))
        raise ProtocolError(ErrorCode.BAD_REQUEST, f"Unknown model {key!r}. Known models: {known}.", request_id)


def check_generate(spec: ModelSpec, p: GenerateParams, request_id: str | None = None) -> None:
    """Reject anything the loaded model cannot do, with a message the app can show as is."""
    bad = _Rejector(spec, request_id)
    bad.check_size(p.width, p.height)
    bad.check_steps(p.steps)
    bad.check_guidance(p.guidance, p.negative_prompt)
    if p.init_image is not None and "img2img" not in spec.modes:
        bad(f"{spec.label} cannot start from an init image.")
    if p.image_strength is not None and p.init_image is None:
        bad("image_strength needs an init_image.")
    if p.image_strength is not None and p.image_strength >= 1.0:
        # mflux would skip every denoising step (Z-Image) or refuse an edit strength of 0 (Qwen-2.1).
        bad("image_strength must be below 1 (1 would return the init image unchanged).")
    if p.scheduler not in (None, "linear"):
        bad(f"{spec.label} supports only its default scheduler.")
    bad.check_output(p.output_path)


def check_edit(spec: ModelSpec, p: EditParams, request_id: str | None = None) -> None:
    bad = _Rejector(spec, request_id)
    if "edit" not in spec.modes:
        bad(f"{spec.label} cannot edit images. Use generate, with an init image for image-to-image.")
    if len(p.references) > spec.max_references:
        bad(f"{spec.label} accepts at most {spec.max_references} reference images, got {len(p.references)}.")
    if (p.width is None) != (p.height is None):
        bad("Give both width and height, or neither (the last reference then sets the aspect ratio).")
    if p.width is not None and p.height is not None:
        bad.check_size(p.width, p.height)
    bad.check_side("output_resolution", p.output_resolution)
    if (p.mask_path is not None or p.auto_mask is not None) and "mask" not in spec.modes:
        bad(f"{spec.label} does not support masks.")
    bad.check_steps(p.steps)
    bad.check_guidance(p.guidance, p.negative_prompt)
    if p.strength <= 0.0:
        bad("strength must be above 0 (0 would change nothing).")
    if p.use_step_cache and not p.use_kv_cache:
        bad("use_step_cache needs use_kv_cache.")
    if p.verify_retries and not p.verify:
        bad("verify_retries needs verify.")
    bad.check_output(p.output_path)


class _Rejector:
    def __init__(self, spec: ModelSpec, request_id: str | None):
        self.spec = spec
        self.request_id = request_id

    def __call__(self, message: str) -> None:
        raise ProtocolError(ErrorCode.BAD_REQUEST, message, self.request_id)

    def check_side(self, name: str, value: int) -> None:
        s = self.spec
        if value % s.size_multiple:
            self(f"{s.label}: {name} must be a multiple of {s.size_multiple}, got {value}.")
        if not s.min_size <= value <= s.max_size:
            self(f"{s.label}: {name} must be between {s.min_size} and {s.max_size}, got {value}.")

    def check_size(self, width: int, height: int) -> None:
        self.check_side("width", width)
        self.check_side("height", height)

    def check_steps(self, steps: int | None) -> None:
        if steps is not None and not self.spec.min_steps <= steps <= MAX_STEPS:
            self(f"{self.spec.label}: steps must be between {self.spec.min_steps} and {MAX_STEPS}, got {steps}.")

    def check_guidance(self, guidance: float | None, negative_prompt: str | None) -> None:
        s = self.spec
        if not s.guidance:
            if guidance is not None:
                self(f"{s.label} runs without guidance; leave guidance unset.")
            if negative_prompt:
                self(f"{s.label} runs without guidance, so it cannot use a negative prompt.")
            return
        if guidance is not None and s.guidance_range is not None:
            low, high = s.guidance_range
            if not low <= guidance <= high:
                self(f"{s.label}: guidance must be between {low} and {high}, got {guidance}.")

    def check_output(self, output_path: str) -> None:
        if self.spec.rgba and Path(output_path).suffix.lower() not in RGBA_SUFFIXES:
            self(f"{self.spec.label} writes transparent images; save as PNG, WebP or TIFF.")
