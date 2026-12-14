"""What Qwartz can run, and whether a folder is ready: one classifier for Hugging Face repos and model folders.

The hub helper classifies search results and inspected repos with `classify_repo`, and the folder scans (the
image worker's `models`, the chat worker's list, the hub helper's `scan`) look at each folder with
`inspect_folder`. So "can Qwartz run this" has one answer everywhere (docs/PROTOCOL.md: Hub helper,
"Classification"; models, "Completeness").

Everything here is plain Python over metadata and files. mlx, mflux and mlx-lm are never imported: the list of
model types mlx-lm runs is read from its installed source files (`mlx_lm_model_types`).
"""

from __future__ import annotations

import ast
import fcntl
import functools
import importlib.metadata
import importlib.util
import json
import logging
import os
import re
import stat
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

log = logging.getLogger(__name__)

INSTALL_RECORD = ".qwartz-install.json"  # written by the hub helper's install (PROTOCOL, install)

# mflux's saved layout: one folder per component, each with its shards and a model.safetensors.index.json.
COMPONENT_DIRS = ("transformer", "vae", "text_encoder")

# quantization_config.quant_method values mlx-lm 0.32.2 converts while loading (utils.py:518-573).
CONVERTED_AT_LOAD = frozenset({"awq", "gptq", "compressed-tensors", "mxfp4", "mxfp8", "fp8", "modelopt", "bitnet"})

# An empty .incomplete file older than this, in a folder where no .lock is held, is a leftover (PROTOCOL).
STALE_MARKER_SECONDS = 3600.0

NOTE_VISION = "Vision part unused"
NOTE_CONVERTED = "Converted at load, untested in Qwartz"
NOTE_UNQUANTIZED = "Unquantized"
REASON_GGUF = "GGUF needs llama.cpp; Qwartz runs MLX models."
REASON_BITSANDBYTES = "bitsandbytes is CUDA-only."
REASON_PYTORCH = "PyTorch-only weights."
REASON_CANT_TELL = "Qwartz can't tell how to run this repo: it has neither mflux's layout nor a config.json model_type."


@functools.cache
def mlx_lm_label() -> str:
    """The installed mlx-lm for messages, such as "mlx-lm 0.32.2" (from its metadata, without importing it)."""
    try:
        return f"mlx-lm {importlib.metadata.version('mlx-lm')}"
    except importlib.metadata.PackageNotFoundError:
        return "mlx-lm"


def no_weights_reason() -> str:
    return f"No model*.safetensors weights; {mlx_lm_label()} can't load this layout."


def unsupported_type_reason(model_type: str) -> str:
    return f"{mlx_lm_label()} doesn't support model type '{model_type}'."


def model_file_reason(label: str | None = None) -> str:
    """Why a config.json with a non-null `model_file` can't run: mlx-lm imports the module it names only with
    `trust_remote_code`, which Qwartz never turns on (mlx_lm/utils.py:458-466). About the model `label` (the chat
    worker's load), else as a classification's reason or a folder's problem."""
    return f"{label or 'It'} needs its own Python code to run (model_file in config.json), which Qwartz never runs."


def needs_model_file(config: object) -> bool:
    """config.json names a `model_file`, which mlx-lm checks before it looks up `model_type`."""
    return isinstance(config, dict) and config.get("model_file") is not None


# Repos ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RepoFile:
    path: str  # relative to the repo root, "/"-separated
    size: int  # bytes; 0 when the source didn't say


@dataclass(frozen=True)
class RepoMeta:
    """What is known about a Hugging Face model repo. `None` means unknown: a search result has no file list,
    and its `config` is the Hub's trimmed copy of config.json (architectures, model_type, sometimes
    quantization_config). `inspect` fills in the file list and the real config.json."""

    repo: str
    sha: str | None = None
    library: str | None = None
    tags: tuple[str, ...] = ()
    pipeline_tag: str | None = None
    gated: str | None = None  # "auto" or "manual"; None when the repo isn't gated
    files: tuple[RepoFile, ...] | None = None
    config: dict | None = None
    license: str | None = None
    downloads: int | None = None
    likes: int | None = None
    last_modified: str | None = None
    params: int | None = None  # the Hub's safetensors parameter count (unpacked for MLX-quantized repos)
    gguf: bool = False  # the Hub's `gguf` field is present
    dtypes: Mapping[str, int] | None = None  # the Hub's safetensors parameter counts per dtype ("U32", "BF16"…)
    index: dict | None = None  # model.safetensors.index.json, when the caller fetched it

    @classmethod
    def from_api(cls, d: Mapping) -> RepoMeta:
        """From one `/api/models` answer: a list item (with `expand[]` fields) or a model's info."""
        repo = d.get("id") or d.get("modelId")
        if not isinstance(repo, str) or not repo:
            raise ValueError("A Hugging Face model answer without an id.")
        tags = tuple(t for t in d.get("tags") or () if isinstance(t, str))
        siblings = d.get("siblings")
        files = None
        if isinstance(siblings, list):
            files = tuple(
                RepoFile(s["rfilename"], _int(s.get("size")) or 0)
                for s in siblings
                if isinstance(s, dict) and isinstance(s.get("rfilename"), str)
            )
        safetensors = d.get("safetensors") if isinstance(d.get("safetensors"), dict) else {}
        parameters = safetensors.get("parameters")
        dtypes = None
        if isinstance(parameters, dict):
            dtypes = {k: v for k, v in parameters.items() if isinstance(k, str) and _int(v) is not None}
        config = d.get("config")
        return cls(
            repo=repo,
            sha=_str(d.get("sha")),
            library=_str(d.get("library_name")),
            tags=tags,
            pipeline_tag=_str(d.get("pipeline_tag")),
            gated=_gated(d.get("gated")),
            files=files,
            config=dict(config) if isinstance(config, dict) else None,
            license=_license(d.get("cardData"), tags),
            downloads=_int(d.get("downloads")),
            likes=_int(d.get("likes")),
            last_modified=_str(d.get("lastModified") or d.get("last_modified")),
            params=_int(safetensors.get("total")),
            gguf=bool(d.get("gguf")),
            dtypes=dtypes,
        )


@dataclass(frozen=True)
class Classification:
    """Whether and how Qwartz can run a repo (PROTOCOL, Hub helper, "Classification")."""

    kind: str  # "chat", "image", "unsupported", or "check" (the search metadata can't settle it)
    reason: str | None = None  # why it can't run, for "unsupported"; written for the user
    notes: tuple[str, ...] = ()  # caveats that don't block it
    base: str | None = None  # chat: the mlx-lm model_type; image: the built-in model it was made from
    bits: int | None = None
    builtin: str | None = None  # the built-in model this repo is

    def to_json(self) -> dict:
        return {
            "kind": self.kind,
            "reason": self.reason,
            "notes": list(self.notes),
            "base": self.base,
            "bits": self.bits,
            "builtin": self.builtin,
        }


def classify_repo(meta: RepoMeta) -> Classification:
    """The PROTOCOL rules, first match wins. With a search result's metadata the answer is preliminary, and
    whatever it can't settle is "check"; with `inspect`'s file list and config.json it is definitive. A known
    file list means `config` is the repo's own config.json (or None), never the Hub's trimmed copy."""
    builtin = _builtin_for(meta.repo)
    names = [f.path for f in meta.files] if meta.files is not None else None
    library = (meta.library or "").lower()
    tags = {t.lower() for t in meta.tags}

    def unsupported(reason: str) -> Classification:
        return Classification("unsupported", reason, builtin=builtin)

    # 1. GGUF. The Hub tags every repo holding .gguf files "gguf", which is the only sign in a search result.
    gguf_files = any(n.lower().endswith(".gguf") for n in names or ())
    if meta.gguf or library in ("gguf", "ggml") or "gguf" in tags or gguf_files:
        return unsupported(REASON_GGUF)
    # 2. mflux image models.
    if library == "mflux" or "mflux" in tags or (names is not None and _mflux_layout(names)):
        return _classify_image(meta, builtin)
    config = meta.config
    model_type = config.get("model_type") if isinstance(config, dict) else None
    model_type = model_type if isinstance(model_type, str) and model_type else None
    supported = model_type is not None and model_type in mlx_lm_model_types()
    if names is not None:
        weights: bool | None = any("/" not in n and fnmatchcase(n, "model*.safetensors") for n in names)
    else:  # a search result: any safetensors weights stand in for model*.safetensors
        weights = True if meta.dtypes or "safetensors" in tags else None
    # 3. Code of its own, which mlx-lm runs only with trust_remote_code: never in Qwartz.
    if needs_model_file(config):
        return unsupported(model_file_reason())
    # 4. A chat model mlx-lm runs.
    if supported and weights:
        return _classify_chat(meta, config, model_type, names, builtin)
    # 5. A model type mlx-lm doesn't implement.
    if model_type is not None and not supported:
        return unsupported(unsupported_type_reason(model_type))
    # 6. PyTorch weights only.
    if names is not None and _pytorch_only(names):
        return unsupported(REASON_PYTORCH)
    # 7. The right model type in a layout mlx-lm can't load.
    if supported and names is not None:
        return unsupported(no_weights_reason())
    # 8. Anything else. Without config.json in a known file list, its absence is known too.
    config_known = config is not None or (names is not None and "config.json" not in names)
    if names is None or not config_known:
        return Classification("check", builtin=builtin)
    return unsupported(REASON_CANT_TELL)


def _classify_image(meta: RepoMeta, builtin: str | None) -> Classification:
    from qwartz import registry  # registry imports this module

    name = meta.repo.rsplit("/", 1)[-1]
    if builtin in registry.MODELS:
        return Classification("image", base=builtin, bits=registry.MODELS[builtin].checkpoints[0].bits, builtin=builtin)
    bits = bits_from_name(name, q_suffix=True)
    try:
        base = identify_by_name(name)
    except NotIdentified as e:
        if e.unsupported:  # a ControlNet, FLUX…: naming its base wouldn't make it run
            return Classification("unsupported", e.reason, builtin=builtin)
        note = f"Image model Qwartz can't identify; after install add a qwartz.toml with base = {_base_choices()}"
        return Classification("image", notes=(note,), bits=bits, builtin=builtin)
    return Classification("image", base=base, bits=bits, builtin=builtin)


def _classify_chat(
    meta: RepoMeta, config: Mapping, model_type: str, names: list[str] | None, builtin: str | None
) -> Classification:
    notes: list[str] = []
    bits = None
    mlx_quantized = False
    quantization = config.get("quantization")
    settings = config.get("quantization_config")
    text_config = config.get("text_config")
    if not isinstance(settings, dict) and isinstance(text_config, dict):
        settings = text_config.get("quantization_config")  # mlx-lm looks there too (utils.py:476-479)
    method = settings.get("quant_method") if isinstance(settings, dict) else None
    if isinstance(quantization, dict):  # MLX-quantized, whatever quantization_config says
        mlx_quantized, bits = True, _bits(quantization.get("bits"))
    elif method is not None:
        spelled = str(method).lower()
        if spelled == "bitsandbytes":
            return Classification("unsupported", REASON_BITSANDBYTES, builtin=builtin)
        if spelled not in CONVERTED_AT_LOAD:
            reason = f"{mlx_lm_label()} can't load '{method}' quantization."
            return Classification("unsupported", reason, builtin=builtin)
        notes.append(NOTE_CONVERTED)
        bits = _bits(settings.get("bits"))
    elif isinstance(settings, dict) and settings:
        if names is not None:
            # The real config.json: without a top-level quantization, mlx-lm reads quantization_config's
            # quant_method (utils.py:520-523), so this one raises KeyError at load.
            reason = f"{mlx_lm_label()} can't load a quantization_config without a quant_method."
            return Classification("unsupported", reason, builtin=builtin)
        # mlx-lm writes quantization_config as a copy of quantization, which has no quant_method (utils.py:1085);
        # the Hub's trimmed config in a search result keeps only that copy, sometimes only its bits ({"bits": 4}).
        mlx_quantized, bits = True, _bits(settings.get("bits"))
    elif names is not None and "hf_quant_config.json" in names:  # ModelOpt's settings file (utils.py:481-487)
        notes.append(NOTE_CONVERTED)
    elif meta.dtypes and "U32" in meta.dtypes:
        # MLX packs quantized weights into uint32. The Hub's trimmed config may have no quantization at all (Phi).
        mlx_quantized = True
    else:
        notes.append(NOTE_UNQUANTIZED)
    if mlx_quantized and bits is None:
        bits = bits_from_name(meta.repo.rsplit("/", 1)[-1])
    if _has_vision_part(config, meta.index):
        notes.append(NOTE_VISION)
    return Classification("chat", notes=tuple(notes), base=model_type, bits=bits, builtin=builtin)


def _mflux_layout(names: Iterable[str]) -> bool:
    """mflux's component layout: transformer/, vae/ and text_encoder/, each with its model.safetensors.index.json
    (where mflux records mflux_version and quantization_level) and shards. diffusers keeps the same folders with
    diffusion_pytorch_model files instead, so it doesn't pass."""
    present = set(names)
    return all(
        f"{c}/model.safetensors.index.json" in present
        and any(n.startswith(f"{c}/") and n.endswith(".safetensors") for n in present)
        for c in COMPONENT_DIRS
    )


def _pytorch_only(names: Iterable[str]) -> bool:
    suffixes = {Path(n).suffix.lower() for n in names}
    return bool(suffixes & {".bin", ".pth", ".pt"}) and ".safetensors" not in suffixes


def _has_vision_part(config: Mapping, index: Mapping | None) -> bool:
    architectures = config.get("architectures")
    if isinstance(architectures, str):
        architectures = [architectures]
    if isinstance(architectures, list) and any(
        isinstance(a, str) and a.endswith("ForConditionalGeneration") for a in architectures
    ):
        return True
    weight_map = index.get("weight_map") if isinstance(index, Mapping) else None
    return isinstance(weight_map, Mapping) and any("vision_tower" in str(k) for k in weight_map)


def _builtin_for(repo: str) -> str | None:
    from qwartz import registry  # registry imports this module

    wanted = repo.casefold()
    for key, spec in registry.MODELS.items():
        if any(c.repo.casefold() == wanted for c in spec.checkpoints):
            return key
    for key, spec in registry.CHAT_MODELS.items():
        if isinstance(spec.repo, str) and spec.repo.casefold() == wanted:
            return key
    return None


# mlx-lm's model types ---------------------------------------------------------------------------------------


@functools.cache
def mlx_lm_model_types() -> frozenset[str]:
    """Every config.json `model_type` the installed mlx-lm can build, read from its files without importing it
    (importing it pulls in mlx and transformers): each `mlx_lm/models/<type>.py` that provides `Model` and
    `ModelArgs`, plus the `MODEL_REMAPPING` keys in `mlx_lm/utils.py` that lead to one (utils.py:48, :200-227)."""
    spec = importlib.util.find_spec("mlx_lm")
    locations = list(spec.submodule_search_locations or ()) if spec is not None else []
    if not locations:
        log.warning("mlx-lm isn't installed, so no chat model type counts as supported")
        return frozenset()
    package = Path(locations[0])
    modules = {path.stem for path in (package / "models").glob("*.py") if _provides_model(path)}
    remapped = {k for k, v in _literal_assignment(package / "utils.py", "MODEL_REMAPPING").items() if v in modules}
    return frozenset(modules | remapped)


def _provides_model(path: Path) -> bool:
    """The module defines or imports `Model` and `ModelArgs` at its top level (solar_open.py imports its Model)."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
        return False
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return {"Model", "ModelArgs"} <= names


def _literal_assignment(path: Path, name: str) -> dict:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
        log.warning("can't read %s", path)
        return {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == name for t in targets) and node.value is not None:
            try:
                value = ast.literal_eval(node.value)
            except ValueError:
                break
            if isinstance(value, dict):
                return {k: v for k, v in value.items() if isinstance(k, str) and isinstance(v, str)}
    log.warning("no %s in %s", name, path)
    return {}


# Names ------------------------------------------------------------------------------------------------------


class NotIdentified(Exception):
    """A name that doesn't settle which built-in image model something is made from. `reason` is written for
    the user. `unsupported` is True when the name names a model Qwartz can't run (a ControlNet, FLUX…), so no
    qwartz.toml can help, and False when it names nothing Qwartz knows."""

    def __init__(self, reason: str, unsupported: bool = False):
        super().__init__(reason)
        self.reason = reason
        self.unsupported = unsupported


def identify_by_name(name: str, *more: str) -> str:
    """The registry key of the built-in image model a name (a folder's, a repo's) points to, from mflux's names
    for each model (`registry.ALIASES`; turbo names win). `more` are further names for the same thing, such as a
    symlink's target: a ControlNet under any of them wins, then each name is searched in turn.
    Raises NotIdentified."""
    from qwartz import registry  # registry imports this module

    candidates = list(dict.fromkeys((name, *more)))
    # ControlNet variants share their base model's name ("qwen-image-2.1-turbo-controlnet-union"), so they're
    # checked first, under every name, however "ControlNet" is spelled.
    if any("controlnet" in re.sub(r"[^a-z0-9]", "", candidate.lower()) for candidate in candidates):
        raise NotIdentified("Based on a ControlNet model, which Qwartz doesn't support yet.", unsupported=True)
    by_length = sorted(
        ((alias, key) for key, aliases in registry.ALIASES.items() for alias in aliases), key=lambda p: -len(p[0])
    )
    for candidate in candidates:
        spelled = normalized_name(candidate)
        for alias, key in by_length:
            if _contains(spelled, alias):
                return key
        for alias, family in registry.UNSUPPORTED_ALIASES:
            if _contains(spelled, alias):
                raise NotIdentified(f"Based on {family}, which Qwartz doesn't support yet.", unsupported=True)
    raise NotIdentified(f"Can't tell which model this is based on. Add a qwartz.toml with base = {_base_choices()}.")


def _base_choices() -> str:
    from qwartz import registry  # registry imports this module

    others = ", ".join(key for key in sorted(registry.MODELS) if key != "qwen-image-2.1")
    return f'"qwen-image-2.1" (or {others})'


def normalized_name(name: str) -> str:
    """Lowercase, with runs of spaces and underscores as one hyphen: "Qwen Image_2.1" is "qwen-image-2.1"."""
    return re.sub(r"[\s_]+", "-", name.lower())


def _contains(name: str, alias: str) -> bool:
    """`alias` appears in `name` as a whole word: "ming" matches "ming-q4", not "dreaming"."""
    return re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", name) is not None


def bits_from_name(name: str, q_suffix: bool = False) -> int | None:
    """Bits from a name: 4 for "…-MLX-4bit", and with `q_suffix` for mflux's "…-q4" too."""
    spelled = name.lower()
    match = re.search(r"(?<![a-z0-9.])(\d{1,2})[-_ ]?bits?(?![a-z0-9])", spelled)
    if match is None and q_suffix:
        match = re.search(r"(?<![a-z0-9])q(\d{1,2})(?![a-z0-9])", spelled)
    return _bits(int(match.group(1))) if match else None


# Folders ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FolderInfo:
    """One look at a folder in the models folder (PROTOCOL, models: chat folders and Completeness)."""

    kind: str  # "image", "chat" or "unknown"
    complete: bool  # no live download markers and no weight file missing
    missing: tuple[str, ...]  # weight files an index names, or a gap in numbered shards, absent; folder-relative
    problem: str | None  # why it can't be used yet, as far as this look can tell; None when nothing is wrong
    record: dict | None  # the hub helper's install record, whatever its status
    size_bytes: int  # its files, hidden entries (.cache, the record) left out
    model_type: str | None  # config.json's model_type, when it has one


def inspect_folder(folder: Path) -> FolderInfo:
    """Kind, completeness and size of one folder (or a symlink to one). Never creates or changes anything in it,
    and never raises for what's inside: an unreadable part is skipped, so check the folder's permissions first.

    The kind: a complete install record that says "image" or "chat" decides; else mflux's component folders
    make an image folder; else a config.json `model_type` mlx-lm runs makes a chat folder."""
    record = read_install_record(folder)
    config = _read_json(folder / "config.json")
    model_type = config.get("model_type") if isinstance(config, dict) else None
    model_type = model_type if isinstance(model_type, str) and model_type else None
    recorded = record.get("kind") if record is not None and record.get("status") == "complete" else None
    if recorded in ("image", "chat"):
        kind = recorded
    elif all(os.path.isdir(folder / c) for c in COMPONENT_DIRS):  # os.path's probes don't raise
        kind = "image"
    elif model_type is not None and model_type in mlx_lm_model_types():
        kind = "chat"
    else:
        kind = "unknown"
    markers = _live_markers(folder)
    missing = _missing_chat_shards(folder) if kind == "chat" else _missing_component_shards(folder)
    problem = None
    if markers:
        problem = f"Incomplete: {_count(markers, 'file')} still downloading or interrupted."
    elif missing:
        problem = f"Incomplete: {_count(len(missing), 'file')} missing (interrupted download?)"
    elif kind == "chat" and needs_model_file(config):
        problem = model_file_reason()
    elif kind == "chat" and not _has_top_model_safetensors(folder):
        problem = no_weights_reason()
    return FolderInfo(
        kind=kind,
        complete=not markers and not missing,
        missing=missing,
        problem=problem,
        record=record,
        size_bytes=_size(folder),
        model_type=model_type,
    )


def read_install_record(folder: Path) -> dict | None:
    """The folder's `.qwartz-install.json` as a dict, or None when it is missing or unreadable."""
    record = _read_json(folder / INSTALL_RECORD)
    return record if isinstance(record, dict) else None


COMMIT = re.compile(r"[0-9a-f]{40}")


def download_commit(folder: Path, path: str = "config.json") -> str | None:
    """The commit `hf download --local-dir` fetched `path` (a repo path) from: the first line of
    `.cache/huggingface/download/<path>.metadata`, which holds the commit, the etag and the time, one per line
    (huggingface_hub `_local_folder.py`, `read_download_metadata`). None when there is no such file or its first
    line isn't a full commit sha. The metadata never names the repo."""
    metadata = folder / ".cache" / "huggingface" / "download" / f"{path}.metadata"
    try:
        with open(metadata, encoding="utf-8") as f:
            commit = f.readline(100).strip()
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return commit if COMMIT.fullmatch(commit) else None


def lock_held(path: Path) -> bool:
    """Whether some process holds an exclusive `flock` on `path` (huggingface_hub holds a file's `.lock` for its
    whole download, file_download.py:1503, and its filelock takes LOCK_EX, filelock/_native/_unix.py:72). Tested
    with a non-blocking shared `flock` on a read-only descriptor, released at once: a shared probe only fails
    against an exclusive lock, so two scans probing the same file at once don't read each other as a download.
    A missing file is free, and is never created. A file that can't be opened counts as held: that can't show a
    download has stopped."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        return True
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def _live_markers(folder: Path) -> int:
    """`*.incomplete` files under `.cache/huggingface/download/`, at any depth, that may belong to a download
    still running or cut short. An empty one older than an hour, in a folder where no `*.lock` is held, is the
    leftover of an attempt that ended, and doesn't count (PROTOCOL, models, Completeness)."""
    root = folder / ".cache" / "huggingface" / "download"
    if not os.path.isdir(root):
        return 0
    now = time.time()
    held: dict[Path, bool] = {}
    count = 0
    try:
        markers = sorted(root.rglob("*.incomplete"))
    except OSError:
        return 0
    for marker in markers:
        try:
            info = marker.stat()
        except OSError:
            continue
        if not stat.S_ISREG(info.st_mode):
            continue
        if info.st_size == 0 and now - info.st_mtime > STALE_MARKER_SECONDS:
            directory = marker.parent
            if directory not in held:
                held[directory] = _any_lock_held(directory)
            if not held[directory]:
                continue
        count += 1
    return count


def _any_lock_held(directory: Path) -> bool:
    try:
        locks = sorted(directory.glob("*.lock"))
    except OSError:
        return True
    return any(lock_held(lock) for lock in locks)


def _missing_chat_shards(folder: Path) -> tuple[str, ...]:
    """The weight files a chat folder lacks (`_missing_shards`). Only model*.safetensors count, since that is
    all mlx-lm loads (utils.py:449); it never reads the index."""
    return _missing_shards(folder, "", stem_prefix="model")


def _missing_component_shards(folder: Path) -> tuple[str, ...]:
    """The weight files each subfolder (mflux's components) lacks (`_missing_shards`), as "<sub>/<file>"."""
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return ()
    missing: list[str] = []
    for name in names:
        if not name.startswith(".") and os.path.isdir(folder / name):
            missing.extend(_missing_shards(folder / name, f"{name}/"))
    return tuple(missing)


# A shard name that carries its count: model-00001-of-00003.safetensors, diffusion_pytorch_model-00002-of-00002…
SHARD_NAME = re.compile(r"(.+)-(\d+)-of-(\d+)\.safetensors")
MAX_SHARDS = 10_000  # a bigger count is a name, not a shard set


def _missing_shards(directory: Path, prefix: str, stem_prefix: str = "") -> tuple[str, ...]:
    """The weight files `directory` should hold and doesn't, each as `prefix` + its name: those its
    model.safetensors.index.json names, or without a usable index, the gaps in shard names that carry their
    count (from 1 to N). Other names, a single model.safetensors or mflux's 0.safetensors, can't show a gap.
    `stem_prefix` limits the shard names that count."""
    expected = _indexed_names(directory / "model.safetensors.index.json")
    if expected is None:
        expected = _names_by_count(directory, stem_prefix)
    return tuple(prefix + name for name in expected if not os.path.isfile(directory / name))


def _indexed_names(index_path: Path) -> list[str] | None:
    """The files an index's weight_map names, sorted. None for no usable index, as mflux decides it
    (weight_loader.py:221-246): missing or unreadable, no weight_map, an empty one, or one naming anything but a
    file beside the index (an absolute path, "..", a subfolder)."""
    index = _read_json(index_path)
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        return None
    names = list(weight_map.values())
    if not all(isinstance(n, str) and n not in ("", "..") and Path(n).name == n for n in names):
        return None
    return sorted(set(names))


def _names_by_count(directory: Path, stem_prefix: str) -> list[str]:
    try:
        present = os.listdir(directory)
    except OSError:
        return []
    expected: set[str] = set()
    for name in present:
        match = SHARD_NAME.fullmatch(name)
        if match is None or not match.group(1).startswith(stem_prefix):
            continue
        stem, number, count = match.groups()
        if not 1 <= int(number) <= int(count) <= MAX_SHARDS:
            continue
        expected.update(f"{stem}-{i:0{len(number)}d}-of-{count}.safetensors" for i in range(1, int(count) + 1))
    return sorted(expected)


def _has_top_model_safetensors(folder: Path) -> bool:
    try:
        return any(os.path.isfile(p) for p in folder.glob("model*.safetensors"))
    except OSError:
        return False


def _size(folder: Path) -> int:
    """Bytes of the folder's files, through symlinks to files, skipping hidden files and folders."""
    total = 0
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in files:
            if name.startswith("."):
                continue
            try:
                total += os.stat(os.path.join(root, name)).st_size
            except OSError:
                continue
    return total


# Fit ----------------------------------------------------------------------------------------------------------


def fit_label(
    kind: str, weight_bytes: int | None, ram_bytes: int, working_set_bytes: int, peak_gb: float | None = None
) -> str | None:
    """The fit label for this Mac, "fits", "tight" or "too_big" (PROTOCOL, Hub helper, Units).

    A chat model (or a "check" result) fits when its weights take at most half the RAM, is tight up to the GPU
    working set, and too big beyond it. An image model compares its base's `peak_gb` with the working set.
    None when there is nothing to compare: an image without a known base, no weight size, or a repo Qwartz
    can't run."""
    if kind == "image":
        if peak_gb is None:
            return None
        return "fits" if peak_gb * 1e9 <= working_set_bytes else "too_big"
    if kind in ("chat", "check") and weight_bytes is not None:
        if weight_bytes <= 0.5 * ram_bytes:
            return "fits"
        return "tight" if weight_bytes <= working_set_bytes else "too_big"
    return None


# Small helpers ----------------------------------------------------------------------------------------------


def _read_json(path: Path) -> object:
    try:
        with open(path, "rb") as f:
            return json.load(f)
    except (OSError, ValueError, UnicodeDecodeError, RecursionError):  # RecursionError: nesting past the limit
        return None


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _bits(value: object) -> int | None:
    if isinstance(value, str) and value.isdigit():
        value = int(value)
    return value if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 16 else None


def _gated(value: object) -> str | None:
    """The Hub says False for an open repo, "auto" or "manual" for a gated one. An old-style True is treated as
    "manual", the stricter of the two."""
    if isinstance(value, str) and value:
        return value
    return "manual" if value is True else None


def _license(card: object, tags: tuple[str, ...]) -> str | None:
    license = card.get("license") if isinstance(card, dict) else None
    if isinstance(license, list):
        license = next((x for x in license if isinstance(x, str)), None)
    if isinstance(license, str) and license:
        return license
    return next((t.removeprefix("license:") for t in tags if t.startswith("license:")), None)
