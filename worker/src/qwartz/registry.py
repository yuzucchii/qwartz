"""The models Qwartz can run, and the rules every request for them must follow.

Both engines (mflux and fake) share this file, so a request the fake engine accepts is one the
real engine accepts too. Facts here come from docs/RECON.md (mflux 0.24.0).

The chat models (`CHAT_MODELS`, `scan_chat`) live here too, for the chat worker and the hub helper. Nothing in
this file imports mlx, mflux or mlx-lm.
"""

from __future__ import annotations

import json
import logging
import os
import tomllib
from collections.abc import Container, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from qwartz.catalog import (
    COMPONENT_DIRS,
    FolderInfo,
    NotIdentified,
    download_commit,
    identify_by_name,
    inspect_folder,
    mlx_lm_model_types,
    model_file_reason,
    needs_model_file,
    normalized_name,
    unsupported_type_reason,
)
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
    # Measured MLX memory in GB between jobs and at the peak (RECON §8), or None when unknown. A custom model
    # copies its base's. The app's memory rule and the hub helper's fit label use them.
    resident_gb: float | None = None
    peak_gb: float | None = None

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
            "resident_gb": self.resident_gb,
            "peak_gb": self.peak_gb,
        }


# Sizes and revisions: Hugging Face API, 2026-12-13. Only pre-quantized checkpoints are listed for now,
# because quantizing at load would first download the 32-33 GB originals (RECON §8). Memory figures: RECON §8,
# measured on the 16 GB M5 (Z-Image q4 holds 2.3 GB and peaks at 6.6 GB; Qwen-Image q4 holds about 10 GB, peaks
# at 14-15 GB).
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
            resident_gb=2.3,
            peak_gb=6.6,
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
            resident_gb=10.0,
            peak_gb=15.0,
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
            resident_gb=10.3,
            peak_gb=15.0,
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
# dashed spelling community repos use. Matched against folder and repo names, longest first, so turbo wins
# (catalog.identify_by_name).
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
    """Every folder (or symlink to one) in `models_dir`: usable ones as specs, the rest with a reason. Chat
    folders belong to the chat worker (`scan_chat`) and appear in neither list."""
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
            spec = _custom_spec(entry)
            if spec is not None:
                specs.append(spec)
        except _NotUsable as e:
            unusable.append(Unusable(entry.name, str(entry), str(e)))
        except OSError as e:
            unusable.append(Unusable(entry.name, str(entry), f"Qwartz can't read this folder: {e.strerror or e}."))
        except Exception as e:  # one odd folder must never take the whole models list down
            log.exception("scanning custom model %s", entry)
            unusable.append(Unusable(entry.name, str(entry), f"Qwartz couldn't check this folder: {e}."))
    return specs, unusable


def _custom_spec(entry: Path) -> ModelSpec | None:
    """The folder's spec, or None for a chat folder (the chat worker's). Raises _NotUsable with the reason. An
    unfinished download is reported as one before anything else (PROTOCOL, models, Completeness). A language
    model mlx-lm can't run, without any of mflux's component folders, gets catalog's reason, not an image base."""
    folder = entry.resolve()
    if not os.access(folder, os.R_OK | os.X_OK):
        raise _NotUsable("Qwartz can't read this folder (check its permissions).")
    info = inspect_folder(folder)
    if info.kind == "chat":
        return None
    if info.problem is not None:
        raise _NotUsable(info.problem)
    layout = any(os.path.isdir(folder / c) for c in COMPONENT_DIRS)
    if info.kind == "unknown" and info.model_type is not None and not layout:
        raise _NotUsable(unsupported_type_reason(info.model_type))
    base_key, label = _identify(folder, entry.name, info.record)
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


def _identify(folder: Path, name: str, record: dict | None = None) -> tuple[str, str | None]:
    """(base registry key, label from qwartz.toml or None). Raises _NotUsable with the reason. First match wins:
    qwartz.toml, mflux_model.json, a complete install `record` with a base, the names (PROTOCOL, models)."""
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
                spelled = normalized_name(model_name)
                for key, aliases in ALIASES.items():
                    if spelled in aliases:
                        return key, label
                raise _NotUsable(f"Based on {model_name}, which Qwartz doesn't support yet.")
    # The hub helper's install record: the base the classifier gave the repo, when it could name one.
    if record is not None and record.get("status") == "complete":
        base = record.get("base")
        if isinstance(base, str) and base:
            if base in MODELS:
                return base, label
            raise _NotUsable(f"Based on {base}, which Qwartz doesn't support yet.")
    # The entry's own name first, then (for a symlink) the name of the folder it points to.
    try:
        return identify_by_name(name, folder.name), label
    except NotIdentified as e:
        raise _NotUsable(e.reason) from None


def _saved_bits(component: Path) -> int | None:
    """The quantization mflux recorded when it saved the weights, or None."""
    try:
        level = json.loads((component / "model.safetensors.index.json").read_text())["metadata"]["quantization_level"]
        return int(level)
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return None


# Chat models ----------------------------------------------------------------------------------------------------
# Local MLX language models for the chat worker (docs/PROTOCOL.md: Chat worker; Hub helper, scan and ChatEntry).
# The chat worker never downloads: a model is usable once a complete folder for it is in the models folder.


@dataclass(frozen=True)
class Sampling:
    """A chat model's sampling defaults. None leaves a setting unset, so mlx-lm's own default applies."""

    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    repetition_penalty: float | None = None

    def to_json(self) -> dict:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "presence_penalty": self.presence_penalty,
            "repetition_penalty": self.repetition_penalty,
        }


@dataclass(frozen=True)
class ChatModelSpec:
    key: str  # a CHAT_MODELS key, or "custom:<folder name>"
    label: str
    repo: str | None  # the pinned repo and commit for a built-in; None for a custom folder
    revision: str | None
    size_bytes: int  # the download size for a built-in; the model*.safetensors weights for a custom folder
    folder_name: str  # the folder it installs to, or is in
    thinking: bool  # it has a reasoning mode
    tools: bool  # it can call tools
    context_limit: int  # default cap on prompt tokens
    max_tokens: int  # default cap on reply tokens
    sampling_think: Sampling | None  # defaults with thinking on; None for a model without thinking
    sampling_plain: Sampling  # defaults with thinking off
    resident_gb: float  # memory once loaded: weights plus the context at its cap (custom: weights + 0.5)
    role: str | None  # "quality" or "fast" for the built-ins
    custom: bool = False
    path: str | None = None  # its folder (the entry in the models folder) when installed

    def to_json(self) -> dict:
        return {
            "key": self.key,
            "label": self.label,
            "repo": self.repo,
            "revision": self.revision,
            "bytes": self.size_bytes,
            "folder_name": self.folder_name,
            "thinking": self.thinking,
            "tools": self.tools,
            "context_limit": self.context_limit,
            "max_tokens": self.max_tokens,
            "sampling_think": self.sampling_think.to_json() if self.sampling_think is not None else None,
            "sampling_plain": self.sampling_plain.to_json(),
            "resident_gb": self.resident_gb,
            "role": self.role,
            "custom": self.custom,
            "path": self.path,
        }


# Repos, commits and sizes: Hugging Face API, 2026-12-13 (RECON §17). `size_bytes` is what install fetches: every
# file at the pinned commit except `*.py`, which install always leaves out. resident_gb: the weights mlx-lm keeps
# plus the KV cache at context_limit (DeepSeek: 5.04 GB without its unused vision tower, 32 KiB a token; Phi:
# 2.15 GB, 384 KiB a token). Sampling: Qwen3.5's recommended settings for the first; Microsoft's example
# (greedy) for Phi. Neither repo ships its own.
CHAT_MODELS: dict[str, ChatModelSpec] = {
    spec.key: spec
    for spec in (
        ChatModelSpec(
            key="deepseek-v4-qwen3.5-9b",
            label="DeepSeek-V4 Qwen3.5 9B",
            repo="digiflow/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit",
            revision="6471ad9cbc5f4de34601d52380bfc0fabdfffc7f",
            size_bytes=5_975_599_072,
            folder_name="DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit",
            thinking=True,
            tools=True,
            context_limit=32768,
            max_tokens=8192,
            sampling_think=Sampling(1.0, 0.95, 20, 0.0, 1.5, None),
            sampling_plain=Sampling(0.7, 0.8, 20, 0.0, 1.5, None),
            resident_gb=6.1,
            role="quality",
        ),
        ChatModelSpec(
            key="phi-3.5-mini",
            label="Phi-3.5 mini",
            repo="tbhrc/phi_3_5_mini_instruct_4bit",
            revision="ba906a71b6d19447f5fc3c9bfcf115ba2e0f6fe6",
            size_bytes=2_152_083_759,  # 2,152,174,857 in the repo, less its three .py files
            folder_name="phi_3_5_mini_instruct_4bit",
            thinking=False,
            tools=False,
            context_limit=4096,
            max_tokens=2048,
            sampling_think=None,
            sampling_plain=Sampling(0.0, None, None, None, None, None),
            resident_gb=3.7,
            role="fast",
        ),
    )
}

# Settings for a custom chat folder, beyond what its template and config.json say.
CUSTOM_CHAT_CONTEXT = 8192
CUSTOM_CHAT_MAX_TOKENS = 2048
CUSTOM_CHAT_SAMPLING = Sampling(temperature=0.7, top_p=0.9)
CUSTOM_CHAT_OVERHEAD_GB = 0.5  # the KV cache and buffers on top of the weights, roughly
MIN_CONTEXT = 256  # the smallest context_limit a chat request may ask for (PROTOCOL, chat)

# How mlx-lm 0.32.2 finds a model's tool parser, without which the chat worker refuses `tools` (PROTOCOL, chat), copied
# so the scan needn't import mlx-lm (tests/test_chat_scan.py checks the copy against it). The parser comes from
# tokenizer_config.json's `tool_parser_type`, else from the TOKENIZER_DEFAULTS of the model type's module, else
# `_infer_tool_parser` (tokenizer_utils.py) finds it from the chat template, when that is one text, by these markers
# (every string of one group)...
TOOL_TEMPLATE_MARKERS: tuple[tuple[str, ...], ...] = (
    ("<minimax:tool_call>",),
    ("<|tool_call>", "<tool_call|>"),
    ("<start_function_call>",),
    ("<longcat_tool_call>",),
    ("<arg_key>",),
    ("<|tool_list_start|>",),
    ("<|tool_call_start|>",),
    ("<tool_call>\\n<function=",),
    ("<tool_call>\n<function=",),
    ("<|tool_calls_section_begin|>",),
    ('<function name="', '<param name="'),
    ("[TOOL_CALLS]",),
    ("<atem:function_calls>",),
    ("<tool_call>", "tool_call.name"),
)
# ...or, failing that, from these tokens in the vocabulary (all of one group).
TOOL_VOCAB_MARKERS: tuple[tuple[str, ...], ...] = (
    ("<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"),
    ("<|tool_call_start|>", "<|tool_call_end|>"),
)
MODEL_TYPE_TOOL_PARSERS: dict[str, str] = {"muse_spark": "muse_spark"}


@dataclass(frozen=True, eq=False)
class _ChatFolder:
    """One chat folder in the models folder, looked at once (`catalog.inspect_folder`)."""

    entry: Path  # the entry in the models folder, not resolved through a symlink
    info: FolderInfo
    builtin: str | None  # the CHAT_MODELS key whose repo it holds, by its record or by its name and commit
    by_record: bool  # a complete install record names its repo

    @property
    def usable(self) -> bool:
        return self.info.problem is None


def scan_chat(models_dir: Path | None) -> tuple[list[ChatModelSpec], list[Unusable]]:
    """The chat models: both built-ins first, installed or not (`path` is their folder, or None), then every
    usable custom chat folder as `custom:<folder name>`. The second list holds the chat folders that can't load
    yet, with the reason: an incomplete download, a `model_file` in config.json, or no model*.safetensors.

    A built-in is installed when a complete folder for its repo is in `models_dir`: one whose complete install
    record names the repo, else one named `folder_name` whose `config.json` was downloaded at the pinned commit
    (`catalog.download_commit`). A record wins over a name. A second complete copy isn't listed again.

    Image folders, folders of neither kind, unreadable entries and links to missing folders are the image
    scan's (`scan_custom`), so each is reported once."""
    folders = _chat_folders(models_dir)
    chosen = {key: _pick_builtin(key, folders) for key in CHAT_MODELS}
    specs = [
        replace(spec, path=str(chosen[key].entry)) if chosen[key] is not None else spec
        for key, spec in CHAT_MODELS.items()
    ]
    unusable: list[Unusable] = []
    for folder in folders:
        name = folder.entry.name
        if any(folder is c for c in chosen.values()):
            continue
        if not folder.usable:
            unusable.append(Unusable(name, str(folder.entry), folder.info.problem))
            continue
        if folder.builtin is not None:
            continue  # another complete copy of a built-in model, which is listed already
        try:
            specs.append(_custom_chat_spec(folder))
        except Exception as e:  # one odd folder must never take the whole list down
            log.exception("scanning custom chat model %s", folder.entry)
            unusable.append(Unusable(name, str(folder.entry), f"Qwartz couldn't check this folder: {e}."))
    return specs, unusable


def find_builtin_chat_folder(spec: ChatModelSpec, models_dir: Path | None) -> Path | None:
    """The complete folder in `models_dir` that holds the built-in chat model `spec` (see `scan_chat`), as the
    entry in the models folder, or None when it isn't installed."""
    if spec.key not in CHAT_MODELS:
        return None
    chosen = _pick_builtin(spec.key, _chat_folders(models_dir))
    return chosen.entry if chosen is not None else None


def get_chat_model(key: str, request_id: str | None = None, models_dir: Path | None = None) -> ChatModelSpec:
    """An installed chat model, from a fresh scan of `models_dir`, with its `path` set. A built-in that isn't
    installed gets `model_missing`; an unknown key, or a custom folder that can't load, gets `bad_request` with
    the problem, but one that can't because of its `model_file` gets `unsupported`, as `check_chat_load` says it
    (PROTOCOL, Chat worker, load)."""
    if key in CHAT_MODELS:
        spec = CHAT_MODELS[key]
        folder = find_builtin_chat_folder(spec, models_dir)
        if folder is None:
            message = f"{spec.label} isn't installed. Install it from the Models screen."
            raise ProtocolError(ErrorCode.MODEL_MISSING, message, request_id)
        return replace(spec, path=str(folder))
    if key.startswith(CUSTOM_PREFIX):
        specs, unusable = scan_chat(models_dir)
        for spec in specs:
            if spec.key == key:
                return spec
        for entry in unusable:
            if CUSTOM_PREFIX + entry.name == key:
                if entry.problem == model_file_reason():
                    label = toml_label(Path(entry.path)) or entry.name
                    raise ProtocolError(ErrorCode.UNSUPPORTED, model_file_reason(label), request_id)
                raise ProtocolError(ErrorCode.BAD_REQUEST, f"{key!r} can't be used: {entry.problem}", request_id)
        message = f"There is no custom chat model {key!r} in {models_dir}."
        raise ProtocolError(ErrorCode.BAD_REQUEST, message, request_id)
    known = ", ".join(CHAT_MODELS)
    message = f"Unknown chat model {key!r}. Known chat models: {known}, or custom:<folder name>."
    raise ProtocolError(ErrorCode.BAD_REQUEST, message, request_id)


def check_chat_load(spec: ChatModelSpec, working_set_gb: float | None, request_id: str | None = None) -> None:
    """What a chat `load` checks before any weights are read, beyond the completeness `get_chat_model` already
    required (PROTOCOL, Chat worker, load). Both chat engines go through it, so the fake engine refuses what the real
    one would, in this order: a `model_file` key, which needs the folder's own Python code and so
    `trust_remote_code` (`unsupported`; mlx-lm checks it before resolving `model_type`, mlx_lm/utils.py:458-472), a
    `model_type` mlx-lm doesn't run (`bad_request`; a folder with a complete install record counts as a chat folder
    whatever its type), and a model larger than this Mac's GPU working set (`too_big`). `working_set_gb` None skips
    the last."""
    if spec.path is None:  # get_chat_model sets it; a spec straight from CHAT_MODELS has none
        raise ProtocolError(ErrorCode.MODEL_MISSING, f"{spec.label} isn't installed.", request_id)
    config = _json_file(Path(spec.path) / "config.json")
    if not isinstance(config, dict):
        raise ProtocolError(ErrorCode.BAD_REQUEST, f"{spec.label}: config.json can't be read.", request_id)
    if needs_model_file(config):  # first, as in mlx-lm, which then never looks up model_type
        raise ProtocolError(ErrorCode.UNSUPPORTED, model_file_reason(spec.label), request_id)
    model_type = config.get("model_type")
    if not isinstance(model_type, str) or model_type not in mlx_lm_model_types():
        if isinstance(model_type, str):
            reason = unsupported_type_reason(model_type)
        else:
            reason = "config.json has no model_type."
        raise ProtocolError(ErrorCode.BAD_REQUEST, f"{spec.label} can't be used: {reason}", request_id)
    if working_set_gb is not None and spec.resident_gb > working_set_gb:
        message = (
            f"{spec.label} needs about {spec.resident_gb:.1f} GB; "
            f"this Mac's GPU working set is {working_set_gb:.1f} GB."
        )
        raise ProtocolError(ErrorCode.TOO_BIG, message, request_id)


def saved_chat_bits(folder: Path) -> int | None:
    """The quantization bits in a chat folder's config.json: MLX's `quantization`, else `quantization_config` (at
    the top or in `text_config`, where mlx-lm also looks; utils.py:476-479). None when unquantized or unreadable."""
    config = _json_file(folder / "config.json")
    if not isinstance(config, dict):
        return None
    text_config = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    candidates = (config.get("quantization"), config.get("quantization_config"), text_config.get("quantization_config"))
    for settings in candidates:
        bits = settings.get("bits") if isinstance(settings, dict) else None
        if isinstance(bits, int) and not isinstance(bits, bool) and 1 <= bits <= 16:
            return bits
    return None


def _chat_folders(models_dir: Path | None) -> list[_ChatFolder]:
    if models_dir is None:
        return []
    try:
        entries = sorted(models_dir.iterdir(), key=lambda e: e.name.lower())
    except OSError:
        return []
    folders: list[_ChatFolder] = []
    for entry in entries:
        if entry.name.startswith("."):
            continue
        try:
            # Files, links to missing folders and unreadable folders are the image scan's to report.
            if not entry.is_dir() or not os.access(entry, os.R_OK | os.X_OK):
                continue
            info = inspect_folder(entry)
        except OSError:
            continue
        if info.kind != "chat":
            continue
        builtin, by_record = builtin_chat_key(entry, info)
        folders.append(_ChatFolder(entry, info, builtin, by_record))
    return folders


def builtin_chat_key(entry: Path, info: FolderInfo) -> tuple[str | None, bool]:
    """(the built-in chat model the folder holds or None, whether a complete install record says so). A complete
    record decides alone; without one, the folder's name and its config.json's download commit must both match."""
    record = info.record
    if record is not None and record.get("status") == "complete":
        repo = record.get("repo")
        wanted = repo.casefold() if isinstance(repo, str) else None
        for key, spec in CHAT_MODELS.items():
            if spec.repo is not None and spec.repo.casefold() == wanted:
                return key, True
        return None, True
    for key, spec in CHAT_MODELS.items():
        if entry.name == spec.folder_name and download_commit(entry) == spec.revision:
            return key, False
    return None, False


def _pick_builtin(key: str, folders: list[_ChatFolder]) -> _ChatFolder | None:
    """The usable folder for a built-in: one named by a record first, then by name; by name within each."""
    candidates = [f for f in folders if f.builtin == key and f.usable]
    candidates.sort(key=lambda f: not f.by_record)  # stable: the scan's name order stays within each
    return candidates[0] if candidates else None


def _custom_chat_spec(folder: _ChatFolder) -> ChatModelSpec:
    """A spec for a usable chat folder that isn't a built-in, with settings from its template and config.json:
    thinking when the chat template has `<think>`, tools when mlx-lm finds a tool parser for it (`has_tool_parser`),
    and the context capped at the model's own `max_position_embeddings` when that is smaller than the default."""
    entry = folder.entry
    templates = _chat_templates(entry)
    thinking = any("<think>" in t for t in templates)
    tools = has_tool_parser(entry, folder.info.model_type)
    weights = _model_weights_bytes(entry)
    return ChatModelSpec(
        key=CUSTOM_PREFIX + entry.name,
        label=toml_label(entry) or entry.name,
        repo=None,
        revision=None,
        size_bytes=weights,
        folder_name=entry.name,
        thinking=thinking,
        tools=tools,
        context_limit=_custom_context_limit(_json_file(entry / "config.json")),
        max_tokens=CUSTOM_CHAT_MAX_TOKENS,
        sampling_think=CUSTOM_CHAT_SAMPLING if thinking else None,
        sampling_plain=CUSTOM_CHAT_SAMPLING,
        resident_gb=weights / 1e9 + CUSTOM_CHAT_OVERHEAD_GB,
        role=None,
        custom=True,
        path=str(entry),
    )


def _chat_templates(folder: Path) -> list[str]:
    """Every chat template the folder's tokenizer can use, where transformers 5 looks for them: chat_template.jinja,
    additional_chat_templates/*.jinja, tokenizer_config.json's `chat_template` (text, or a list of named
    templates), and the older chat_template.json."""
    texts: list[str] = []
    for path in (folder / "chat_template.jinja", *sorted((folder / "additional_chat_templates").glob("*.jinja"))):
        try:
            texts.append(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            continue
    for name in ("tokenizer_config.json", "chat_template.json"):
        data = _json_file(folder / name)
        template = data.get("chat_template") if isinstance(data, dict) else None
        if isinstance(template, str):
            texts.append(template)
        elif isinstance(template, list):
            texts.extend(t["template"] for t in template if isinstance(t, dict) and isinstance(t.get("template"), str))
    return texts


def has_tool_parser(folder: Path, model_type: str | None) -> bool:
    """Whether mlx-lm 0.32.2 gives the folder's tokenizer a tool parser (tokenizer_utils.py: `load`). A parser name it
    doesn't have fails the load, not the scan."""
    config = _json_file(folder / "tokenizer_config.json")
    config = config if isinstance(config, dict) else {}
    if config.get("tool_parser_type", MODEL_TYPE_TOOL_PARSERS.get(model_type or "")) is not None:
        return True
    return infers_tool_parser(_single_chat_template(folder, config), _TokenizerVocab(folder))


def infers_tool_parser(template: str | None, vocab: Container[str]) -> bool:
    """Whether mlx-lm's `_infer_tool_parser` finds a parser for a tokenizer whose `chat_template` is `template` (None
    when it isn't one text) and whose vocabulary is `vocab`."""
    if template is not None and any(all(m in template for m in group) for group in TOOL_TEMPLATE_MARKERS):
        return True
    return any(all(token in vocab for token in group) for group in TOOL_VOCAB_MARKERS)


def _single_chat_template(folder: Path, tokenizer_config: dict) -> str | None:
    """`tokenizer.chat_template` as transformers 5 loads it from the folder, when that is one text: chat_template.jinja
    replaces tokenizer_config.json's template, and templates in additional_chat_templates, or a list of named ones in
    tokenizer_config.json, make it a dict (tokenization_utils_base.py: `_from_pretrained`, `__init__`)."""
    if any((folder / "additional_chat_templates").glob("*.jinja")):
        return None
    jinja = folder / "chat_template.jinja"
    if jinja.is_file():
        try:
            return jinja.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return None
    template = tokenizer_config.get("chat_template")
    return template if isinstance(template, str) else None


class _TokenizerVocab:
    """The folder's tokenizer vocabulary, as far as a search of tokenizer.json and tokenizer_config.json (its added
    tokens) tells: a token is in it when either file holds it as a JSON string. The files are read once, when first
    asked, so a template marker that already decided costs no read of a large tokenizer.json."""

    def __init__(self, folder: Path):
        self._folder = folder
        self._texts: list[bytes] | None = None

    def __contains__(self, token: object) -> bool:
        if self._texts is None:
            self._texts = []
            for name in ("tokenizer.json", "tokenizer_config.json"):
                try:
                    self._texts.append((self._folder / name).read_bytes())
                except OSError:
                    continue
        needle = json.dumps(token).encode()
        return any(needle in text for text in self._texts)


def _custom_context_limit(config: object) -> int:
    limits = [CUSTOM_CHAT_CONTEXT]
    if isinstance(config, dict):
        for source in (config, config.get("text_config")):
            value = source.get("max_position_embeddings") if isinstance(source, dict) else None
            if isinstance(value, int) and not isinstance(value, bool) and value >= MIN_CONTEXT:
                limits.append(value)
    return min(limits)


def _model_weights_bytes(folder: Path) -> int:
    """The model*.safetensors files at the folder's top, all mlx-lm loads (mlx_lm/utils.py:449)."""
    total = 0
    for path in folder.glob("model*.safetensors"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            continue
    return total


def toml_label(folder: Path) -> str | None:
    """A `label` from the folder's qwartz.toml, as image folders have; anything unreadable is no label."""
    try:
        data = tomllib.loads((folder / "qwartz.toml").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return None
    label = data.get("label")
    return label if isinstance(label, str) and label else None


def _json_file(path: Path) -> object:
    try:
        with open(path, "rb") as f:
            return json.load(f)
    except (OSError, ValueError, UnicodeDecodeError, RecursionError):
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
