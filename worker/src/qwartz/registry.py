"""The models Qwartz can run, and the rules every request for them must follow.

Both engines (mflux and fake) share this file, so a request the fake engine accepts is one the
real engine accepts too. Facts here come from docs/RECON.md (mflux 0.24.0).
"""

from __future__ import annotations

import json
import logging
import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from qwartz.protocol import EditParams, ErrorCode, GenerateParams, ProtocolError

log = logging.getLogger(__name__)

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
    custom: bool = False  # found in the custom models folder (see scan_custom)
    base: str | None = None  # for a custom model, the built-in key whose rules it follows

    def checkpoint_for(self, repo: str | None) -> Checkpoint:
        if self.custom:
            own = self.checkpoints[0]
            if repo is None or repo == own.repo:
                return own
            raise ProtocolError(ErrorCode.BAD_REQUEST, f"{self.label} uses its own folder; leave checkpoint unset.")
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
            "custom": self.custom,
            "base": self.base,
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


def get_model(key: str, request_id: str | None = None, models_dir: Path | None = None) -> ModelSpec:
    """A built-in model, or a custom one found by scanning `models_dir` again."""
    if key in MODELS:
        return MODELS[key]
    if key.startswith(CUSTOM_PREFIX):
        specs, unusable = scan_custom(models_dir)
        for spec in specs:
            if spec.key == key:
                return spec
        for entry in unusable:
            if CUSTOM_PREFIX + entry.name == key:
                raise ProtocolError(ErrorCode.BAD_REQUEST, f"{key!r} can't be used: {entry.problem}", request_id)
        raise ProtocolError(ErrorCode.BAD_REQUEST, f"There is no custom model {key!r} in {models_dir}.", request_id)
    known = ", ".join(sorted(MODELS))
    raise ProtocolError(ErrorCode.BAD_REQUEST, f"Unknown model {key!r}. Known models: {known}.", request_id)


# Custom models --------------------------------------------------------------------------------------
# Folders in the custom models folder (docs/PROTOCOL.md, models) run with the rules of the built-in model
# they were made from. Nothing here imports mflux, so the fake engine accepts exactly the same folders.

CUSTOM_PREFIX = "custom:"

# mflux's own names for each registry key (AVAILABLE_MODELS[...].aliases, mflux 0.24.0), plus the
# dashed spelling community repos use. Matched against folder names, longest first, so turbo wins.
ALIASES: dict[str, tuple[str, ...]] = {
    "qwen-image-2.1-turbo": (
        "qwen-image-2.1-turbo", "qwen-image-21-turbo", "qwen-image-turbo-21", "qwen-2.1-turbo", "qwen-image-2-1-turbo",
    ),
    "qwen-image-2.1": ("qwen-image-2.1", "qwen-image-21", "qwen-2.1", "qwen-image-2-1"),
    "z-image-turbo": ("z-image-turbo", "zimage-turbo"),
}  # fmt: skip

# Names of mflux models Qwartz can't run yet, checked after ALIASES.
UNSUPPORTED_ALIASES: tuple[tuple[str, str], ...] = (
    ("z-image", "Z-Image (base)"),
    ("zimage", "Z-Image (base)"),
    ("flux", "FLUX"),
    ("anima", "Anima"),
    ("iris", "Iris"),
    ("ming", "Ming-Image"),
    ("qwen-image", "Qwen-Image"),
)

# The weight folders each family needs (the families' weight definitions in mflux 0.24.0).
COMPONENTS: dict[str, tuple[str, ...]] = {
    "z_image": ("transformer", "vae", "text_encoder"),
    "qwen21": ("transformer", "vae", "text_encoder"),
}


@dataclass(frozen=True)
class Unusable:
    """A folder in the custom models folder that can't run, and why (written for the user)."""

    name: str
    path: str
    problem: str

    def to_json(self) -> dict:
        return {"name": self.name, "path": self.path, "problem": self.problem}


class _NotUsable(Exception):
    pass


def default_models_dir(environ: Mapping[str, str] = os.environ) -> Path:
    """`$XDG_CONFIG_HOME/qwartz/models`, else `~/.config/qwartz/models` (a relative XDG value is ignored)."""
    config = environ.get("XDG_CONFIG_HOME", "")
    root = Path(config) if config and Path(config).is_absolute() else Path.home() / ".config"
    return root / "qwartz" / "models"


def scan_custom(models_dir: Path | None) -> tuple[list[ModelSpec], list[Unusable]]:
    """Every folder (or symlink to one) in `models_dir`: usable ones as specs, the rest with a reason."""
    if models_dir is None:
        return [], []
    try:
        entries = sorted(models_dir.iterdir(), key=lambda e: e.name.lower())
    except OSError:  # missing or unreadable folder: nothing to offer
        return [], []
    specs: list[ModelSpec] = []
    unusable: list[Unusable] = []
    for entry in entries:
        if entry.name.startswith("."):
            continue
        try:
            if entry.is_symlink() and not entry.exists():
                raise _NotUsable(f"The link points to a missing folder: {os.readlink(entry)}")
            if not entry.is_dir():
                continue
            specs.append(_custom_spec(entry))
        except _NotUsable as e:
            unusable.append(Unusable(entry.name, str(entry), str(e)))
        except OSError as e:
            unusable.append(Unusable(entry.name, str(entry), f"Qwartz can't read this folder: {e.strerror or e}."))
        except Exception as e:  # one odd folder must never take the whole models list down
            log.exception("scanning custom model %s", entry)
            unusable.append(Unusable(entry.name, str(entry), f"Qwartz couldn't check this folder: {e}."))
    return specs, unusable


def _custom_spec(entry: Path) -> ModelSpec:
    folder = entry.resolve()
    if not os.access(folder, os.R_OK | os.X_OK):
        raise _NotUsable("Qwartz can't read this folder (check its permissions).")
    base_key, label = _identify(folder, entry.name)
    base = MODELS[base_key]
    components = COMPONENTS[base.family]
    locked = [c for c in components if (folder / c).is_dir() and not os.access(folder / c, os.R_OK | os.X_OK)]
    if locked:
        raise _NotUsable(f"Qwartz can't read {', '.join(locked)} in this folder (check its permissions).")
    shards = {c: sorted((folder / c).glob("*.safetensors")) if (folder / c).is_dir() else [] for c in components}
    missing = [c for c in components if not shards[c]]
    if missing:
        raise _NotUsable(f"Missing weights in: {', '.join(missing)}.")
    checkpoint = Checkpoint(
        repo=str(folder),
        revision=None,
        bits=_saved_bits(folder / components[0]),
        size_bytes=sum(path.stat().st_size for paths in shards.values() for path in paths),
        custom=True,
    )
    return replace(
        base, key=CUSTOM_PREFIX + entry.name, label=label or entry.name, checkpoints=(checkpoint,), custom=True, base=base_key
    )


def _identify(folder: Path, name: str) -> tuple[str, str | None]:
    """(base registry key, label from qwartz.toml or None). Raises _NotUsable with the reason."""
    label = None
    settings = folder / "qwartz.toml"
    if settings.is_file():
        try:
            data = tomllib.loads(settings.read_text(encoding="utf-8"))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
            raise _NotUsable(f"qwartz.toml can't be read: {e}.") from None
        label = data.get("label") if isinstance(data.get("label"), str) else None
        base = data.get("base")
        if base is not None:
            if not isinstance(base, str):
                raise _NotUsable('qwartz.toml: base must be text, like base = "qwen-image-2.1".')
            if base not in MODELS:
                known = ", ".join(sorted(MODELS))
                raise _NotUsable(f'qwartz.toml: base "{base}" isn\'t a model Qwartz knows. Known: {known}.')
            return base, label
    saved = folder / "mflux_model.json"
    if saved.is_file():
        try:
            info = json.loads(saved.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            info = None
        if isinstance(info, dict):
            for candidate in (info.get("base_model"), info.get("model_name")):
                if isinstance(candidate, str) and candidate in MODELS:
                    return candidate, label
            if isinstance(info.get("base_model"), str):
                raise _NotUsable(f"Based on {info['base_model']}, which Qwartz doesn't support yet.")
            # A save of a built-in model records its registry key as model_name (a repo id has a "/").
            model_name = info.get("model_name")
            if isinstance(model_name, str) and "/" not in model_name:
                spelled = _normalized(model_name)
                for key, aliases in ALIASES.items():
                    if spelled in aliases:
                        return key, label
                raise _NotUsable(f"Based on {model_name}, which Qwartz doesn't support yet.")
    # The entry's own name first, then (for a symlink) the name of the folder it points to.
    candidates = list(dict.fromkeys((name, folder.name)))
    # ControlNet variants share their base model's name ("qwen-image-2.1-turbo-controlnet-union"), so they're
    # checked first, under every name, however "ControlNet" is spelled.
    if any("controlnet" in re.sub(r"[^a-z0-9]", "", candidate.lower()) for candidate in candidates):
        raise _NotUsable("Based on a ControlNet model, which Qwartz doesn't support yet.")
    by_length = sorted(((alias, key) for key, aliases in ALIASES.items() for alias in aliases), key=lambda p: -len(p[0]))
    for candidate in candidates:
        normalized = _normalized(candidate)
        for alias, key in by_length:
            if _contains(normalized, alias):
                return key, label
        for alias, family in UNSUPPORTED_ALIASES:
            if _contains(normalized, alias):
                raise _NotUsable(f"Based on {family}, which Qwartz doesn't support yet.")
    others = ", ".join(key for key in sorted(MODELS) if key != "qwen-image-2.1")
    raise _NotUsable(
        f'Can\'t tell which model this is based on. Add a qwartz.toml with base = "qwen-image-2.1" (or {others}).'
    )


def _normalized(name: str) -> str:
    """Lowercase, with runs of spaces and underscores as one hyphen: "Qwen Image_2.1" is "qwen-image-2.1"."""
    return re.sub(r"[\s_]+", "-", name.lower())


def _contains(name: str, alias: str) -> bool:
    """`alias` appears in `name` as a whole word: "ming" matches "ming-q4", not "dreaming"."""
    return re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", name) is not None


def _saved_bits(component: Path) -> int | None:
    """The quantization mflux recorded when it saved the weights, or None."""
    try:
        level = json.loads((component / "model.safetensors.index.json").read_text())["metadata"]["quantization_level"]
        return int(level)
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return None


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
