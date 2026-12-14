"""catalog: one classifier for Hugging Face repos (search, inspect) and model folders (the scans).

Repo metadata comes from recorded `/api/models/<repo>?blobs=true` answers in `fixtures/hub/<org>--<name>/`
(anonymous calls, 2026-12-13), with the repo's own `config.json` in `files/`. Nothing here touches the network.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import flock_held_by_another_process, make_chat_folder, make_model_folder

from qwartz import catalog
from qwartz.catalog import (
    INSTALL_RECORD,
    Classification,
    NotIdentified,
    RepoFile,
    RepoMeta,
    classify_repo,
    fit_label,
    identify_by_name,
    inspect_folder,
    mlx_lm_model_types,
)

FIXTURES = Path(__file__).parent / "fixtures" / "hub"
DIGIFLOW = "digiflow/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit"
PHI = "tbhrc/phi_3_5_mini_instruct_4bit"
Z_IMAGE = "mflux-community/z-image-turbo-mflux-q4"
GGUF = "mradermacher/Qwen3.5-9B-USS-Emergent-i1-GGUF"
BNB = "unsloth/Llama-3.2-1B-Instruct-bnb-4bit"
WHISPER = "mlx-community/whisper-tiny-mlx-q4"
BF16 = "mlx-community/Qwen3-0.6B-bf16"
AWQ = "Qwen/Qwen2.5-0.5B-Instruct-AWQ"

NO_WEIGHTS = "No model*.safetensors weights; mlx-lm 0.32.2 can't load this layout."
MODEL_FILE = "It needs its own Python code to run (model_file in config.json), which Qwartz never runs."
GIB = 1 << 30


def recorded(repo: str, *, search: bool = False) -> RepoMeta:
    """A recorded repo as `inspect` sees it: its file list, and its own config.json instead of the Hub's
    trimmed one. `search=True` gives what a search result has instead: no file list, the trimmed config."""
    folder = FIXTURES / repo.replace("/", "--")
    info = json.loads((folder / "info.json").read_text())
    if search:
        info.pop("siblings")
        return RepoMeta.from_api(info)
    meta = RepoMeta.from_api(info)
    config = folder / "files" / "config.json"
    if config.is_file():
        meta = replace(meta, config=json.loads(config.read_text()))
    return meta


def synthetic(*paths: str, config: dict | None = None, **fields) -> RepoMeta:
    return RepoMeta(repo="someone/thing", files=tuple(RepoFile(p, 1) for p in paths), config=config, **fields)


# Repos --------------------------------------------------------------------------------------------------


def test_default_big_chat_model_is_chat_vlm_note():
    for meta in (recorded(DIGIFLOW), recorded(DIGIFLOW, search=True)):
        c = classify_repo(meta)
        assert (c.kind, c.reason, c.base, c.bits) == ("chat", None, "qwen3_5", 4)
        assert "Vision part unused" in c.notes
        assert "Unquantized" not in c.notes


def test_phi_is_chat_despite_transformers_library():
    for meta in (recorded(PHI), recorded(PHI, search=True)):
        assert meta.library == "transformers"
        c = classify_repo(meta)
        assert (c.kind, c.base, c.bits, c.notes) == ("chat", "phi3", 4, ())


def test_builtin_chat_repos_name_their_registry_key():
    assert classify_repo(recorded(DIGIFLOW)).builtin == "deepseek-v4-qwen3.5-9b"
    assert classify_repo(recorded(PHI)).builtin == "phi-3.5-mini"


def test_gguf_tagged_mlx_is_unsupported():
    for meta in (recorded(GGUF), recorded(GGUF, search=True)):
        assert "mlx" in meta.tags
        c = classify_repo(meta)
        assert c.kind == "unsupported"
        assert c.reason.startswith("GGUF needs llama.cpp")
    # Each signal alone is enough: a *.gguf file, the Hub's gguf field, the library, the tag.
    assert classify_repo(synthetic("model.Q4_K_M.gguf", config={})).kind == "unsupported"
    assert classify_repo(RepoMeta(repo="a/b", gguf=True)).kind == "unsupported"
    assert classify_repo(RepoMeta(repo="a/b", library="gguf")).kind == "unsupported"
    assert classify_repo(RepoMeta(repo="a/b", tags=("gguf",))).kind == "unsupported"


def test_mflux_repo_is_image_with_base():
    for meta in (recorded(Z_IMAGE), recorded(Z_IMAGE, search=True)):
        c = classify_repo(meta)
        assert (c.kind, c.base, c.builtin, c.bits, c.reason) == ("image", "z-image-turbo", "z-image-turbo", 4, None)


def test_mflux_layout_without_the_library_is_image():
    # An mflux save uploaded by hand (the user's Heretic folder came from one): no library, mflux's components.
    files = ("0.safetensors", "model.safetensors.index.json")
    layout = [f"{c}/{f}" for c in ("transformer", "vae", "text_encoder") for f in files]
    meta = replace(synthetic(*layout, config={}), repo="someone/Qwen-Image-2.1-Heretic-mlx-4bit")
    c = classify_repo(meta)
    assert (c.kind, c.base, c.bits, c.builtin) == ("image", "qwen-image-2.1", 4, None)
    # diffusers keeps the same folders with other file names; that's not mflux's layout.
    diffusers = ["transformer/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.safetensors",
                 "text_encoder/model.safetensors", "model_index.json"]  # fmt: skip
    assert classify_repo(synthetic(*diffusers, config={})).kind == "unsupported"


def test_image_repo_names_decide_the_base_or_say_why_not():
    unknown = classify_repo(RepoMeta(repo="someone/my-diffusion-q4", library="mflux"))
    assert (unknown.kind, unknown.base, unknown.reason) == ("image", None, None)
    (note,) = unknown.notes
    assert note.startswith("Image model Qwartz can't identify; after install add a qwartz.toml with base = ")
    flux = classify_repo(RepoMeta(repo="someone/flux-dev-mflux-4bit", library="mflux"))
    assert (flux.kind, flux.reason) == ("unsupported", "Based on FLUX, which Qwartz doesn't support yet.")
    controlnet = classify_repo(RepoMeta(repo="someone/Z-Image-Turbo-Fun-Controlnet-Union", library="mflux"))
    assert controlnet.kind == "unsupported" and "ControlNet" in controlnet.reason


def test_bitsandbytes_is_unsupported():
    for meta in (recorded(BNB), recorded(BNB, search=True)):
        c = classify_repo(meta)
        assert c.kind == "unsupported"
        assert "bitsandbytes" in c.reason
        assert c.reason == "bitsandbytes is CUDA-only."


def test_unknown_quantization_method_is_unsupported():
    config = {"model_type": "llama", "quantization_config": {"quant_method": "hqq"}}
    c = classify_repo(synthetic("model.safetensors", config=config))
    assert (c.kind, c.reason) == ("unsupported", "mlx-lm 0.32.2 can't load 'hqq' quantization.")


def test_unknown_model_type_is_unsupported():
    c = classify_repo(synthetic("model.safetensors", "config.json", config={"model_type": "nonesuch"}))
    assert (c.kind, c.reason) == ("unsupported", "mlx-lm 0.32.2 doesn't support model type 'nonesuch'.")
    # A real one: Whisper is tagged mlx, but mlx-lm doesn't run it (rule 5 comes before "PyTorch-only").
    for meta in (recorded(WHISPER), recorded(WHISPER, search=True)):
        assert classify_repo(meta).reason == "mlx-lm 0.32.2 doesn't support model type 'whisper'."


def test_awq_is_chat_converted_at_load():
    c = classify_repo(recorded(AWQ))
    assert (c.kind, c.base, c.bits) == ("chat", "qwen2", 4)
    assert "Converted at load, untested in Qwartz" in c.notes
    for method in ("gptq", "compressed-tensors", "mxfp4", "mxfp8", "fp8", "modelopt", "bitnet"):
        config = {"model_type": "llama", "quantization_config": {"quant_method": method}}
        notes = classify_repo(synthetic("model.safetensors", config=config)).notes
        assert notes == ("Converted at load, untested in Qwartz",), method


def test_quantization_read_where_mlx_lm_reads_it():
    nested = {"model_type": "llama", "text_config": {"quantization_config": {"quant_method": "awq", "bits": 4}}}
    c = classify_repo(synthetic("model.safetensors", config=nested))
    assert (c.notes, c.bits) == (("Converted at load, untested in Qwartz",), 4)
    modelopt = classify_repo(synthetic("model.safetensors", "hf_quant_config.json", config={"model_type": "llama"}))
    assert modelopt.notes == ("Converted at load, untested in Qwartz",)
    # The weights' names show a vision part too.
    index = {"weight_map": {"vision_tower.blocks.0.weight": "model.safetensors", "lm_head.weight": "model.safetensors"}}
    config = {"model_type": "llama", "quantization": {"bits": 8}}
    vlm = classify_repo(replace(synthetic("model.safetensors", config=config), index=index))
    assert (vlm.bits, vlm.notes) == (8, ("Vision part unused",))


def test_quantization_config_without_quant_method_needs_quantization_beside_it():
    # mlx-lm reads quantization_config["quant_method"] whenever there's no top-level quantization
    # (utils.py:520-523), so with the real config.json known that config fails at load.
    cant_load = "mlx-lm 0.32.2 can't load a quantization_config without a quant_method."
    config = {"model_type": "llama", "quantization_config": {"bits": 4, "group_size": 64}}
    c = classify_repo(synthetic("config.json", "model.safetensors", config=config))
    assert (c.kind, c.reason) == ("unsupported", cant_load)
    nested = {"model_type": "llama", "text_config": {"quantization_config": {"bits": 4}}}
    assert classify_repo(synthetic("config.json", "model.safetensors", config=nested)).reason == cant_load
    # mlx-lm writes both keys, and then quantization wins.
    both = {**config, "quantization": {"bits": 4, "group_size": 64}}
    assert classify_repo(synthetic("config.json", "model.safetensors", config=both)).kind == "chat"
    # A search result's trimmed config keeps only the copy (digiflow's {"bits": 4}): still MLX-quantized there.
    search = classify_repo(RepoMeta(repo="someone/thing", config=config, tags=("safetensors",)))
    assert (search.kind, search.bits, search.notes) == ("chat", 4, ())


def test_bf16_is_chat_unquantized():
    for meta in (recorded(BF16), recorded(BF16, search=True)):
        c = classify_repo(meta)
        assert (c.kind, c.base, c.bits, c.notes) == ("chat", "qwen3", None, ("Unquantized",))


def test_search_meta_without_files_or_config_is_check():
    assert classify_repo(RepoMeta(repo="someone/thing")).kind == "check"
    assert classify_repo(RepoMeta(repo="someone/thing", config={})).kind == "check"  # bert-base-uncased-mlx, say
    # A supported model_type with no sign of safetensors in the search metadata: inspect settles it.
    assert classify_repo(RepoMeta(repo="someone/thing", config={"model_type": "llama"})).kind == "check"
    # With the file list known but config.json not fetched yet, it's still open.
    assert classify_repo(synthetic("config.json", "model.safetensors")).kind == "check"


def test_supported_type_without_model_safetensors_is_unsupported():
    c = classify_repo(synthetic("weights.00.safetensors", "config.json", config={"model_type": "llama"}))
    assert (c.kind, c.reason) == ("unsupported", NO_WEIGHTS)
    # mlx-lm reads model*.safetensors at the top only (utils.py:449).
    nested = classify_repo(synthetic("sub/model.safetensors", "config.json", config={"model_type": "llama"}))
    assert nested.reason == NO_WEIGHTS
    # Rule 8: known files, no mflux layout, no model_type.
    c = classify_repo(synthetic("README.md", "weights.npz", "notes.txt", config={}))
    assert c.kind == "unsupported"
    assert c.reason == (
        "Qwartz can't tell how to run this repo: it has neither mflux's layout nor a config.json model_type."
    )
    # No config.json in the file list means its absence is known.
    assert classify_repo(synthetic("README.md", "model.safetensors")).kind == "unsupported"


def test_a_model_file_key_is_unsupported():
    # mlx-lm imports the module model_file names only with trust_remote_code, which Qwartz never turns on, and it
    # checks the key before it looks up model_type (mlx_lm/utils.py:458-466).
    config = {"model_type": "llama", "model_file": "arch.py", "quantization": {"bits": 4, "group_size": 64}}
    meta = RepoMeta(
        repo="someone/custom-llama-4bit",
        sha="a" * 40,
        files=(RepoFile("config.json", 100), RepoFile("model.safetensors", 10**9)),
        config=config,
    )
    c = classify_repo(meta)
    assert (c.kind, c.reason) == ("unsupported", MODEL_FILE)
    # In a search result too, when the trimmed config keeps the key; and before the model type is looked up.
    assert classify_repo(RepoMeta(repo="someone/x", config=config, tags=("safetensors",))).reason == MODEL_FILE
    other = {**config, "model_type": "my_arch"}
    assert classify_repo(synthetic("config.json", "model.safetensors", config=other)).reason == MODEL_FILE
    # A null model_file is no model_file, as mlx-lm reads it.
    assert classify_repo(replace(meta, config={**config, "model_file": None})).kind == "chat"


def test_pytorch_only_weights_are_unsupported():
    c = classify_repo(synthetic("config.json", "pytorch_model.bin", config={"model_type": "llama"}))
    assert (c.kind, c.reason) == ("unsupported", "PyTorch-only weights.")
    assert classify_repo(synthetic("config.json", "consolidated.00.pth", config={})).reason == "PyTorch-only weights."


def test_gated_false_becomes_none():
    base = {"id": "a/b", "sha": "0" * 40, "tags": ["mlx"]}
    assert RepoMeta.from_api({**base, "gated": False}).gated is None
    assert RepoMeta.from_api(base).gated is None
    assert RepoMeta.from_api({**base, "gated": "manual"}).gated == "manual"
    assert RepoMeta.from_api({**base, "gated": "auto"}).gated == "auto"


def test_from_api_reads_the_recorded_fields():
    meta = recorded(DIGIFLOW)
    assert meta.repo == DIGIFLOW
    assert meta.sha == "6471ad9cbc5f4de34601d52380bfc0fabdfffc7f"
    assert (meta.library, meta.pipeline_tag, meta.license, meta.gated) == ("mlx", "text-generation", "apache-2.0", None)
    assert meta.params == 9_409_813_744
    assert meta.dtypes == {"U32": 8_952_741_888, "BF16": 457_071_856}
    assert isinstance(meta.downloads, int) and isinstance(meta.likes, int) and meta.last_modified
    sizes = {f.path: f.size for f in meta.files}
    assert sizes["model-00001-of-00002.safetensors"] == 5_349_769_710
    assert sum(sizes.values()) == 5_975_599_072  # the pinned download size (plan, Global Constraints)
    search = recorded(DIGIFLOW, search=True)
    assert search.files is None
    assert search.config["quantization_config"] == {"bits": 4}  # the Hub trims config.json to this
    assert recorded(GGUF).gguf is True and recorded(DIGIFLOW).gguf is False


def test_classification_to_json():
    c = Classification(kind="chat", reason=None, notes=("Vision part unused",), base="qwen3_5", bits=4, builtin=None)
    assert c.to_json() == {
        "kind": "chat", "reason": None, "notes": ["Vision part unused"], "base": "qwen3_5", "bits": 4, "builtin": None,
    }  # fmt: skip
    json.dumps(classify_repo(recorded(DIGIFLOW)).to_json())


def test_mlx_lm_model_types_include_defaults_without_importing_mlx():
    code = (
        "import json, sys\n"
        "from qwartz import catalog\n"
        "types = catalog.mlx_lm_model_types()\n"
        "heavy = ('mlx', 'mlx_lm', 'mflux', 'transformers', 'torch')\n"
        "print(json.dumps({'types': sorted(types), 'loaded': [m for m in heavy if m in sys.modules]}))\n"
    )
    result = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60, check=True)
    answer = json.loads(result.stdout)
    types = set(answer["types"])
    assert {"qwen3_5", "phi3"} <= types
    assert "mistral" in types  # only through MODEL_REMAPPING (mistral -> llama)
    assert not types & {"base", "cache", "rope_utils", "switch_layers", "__init__"}
    assert "whisper" not in types
    assert answer["loaded"] == []


def test_identify_by_name_matches_registry_rules():
    assert identify_by_name("Qwen-Image-2.1-Heretic-mlx-4bit") == "qwen-image-2.1"
    assert identify_by_name("my_qwen-image-2.1-turbo") == "qwen-image-2.1-turbo"
    assert identify_by_name("z-image-turbo finetune") == "z-image-turbo"
    assert identify_by_name("qwen-image-2-1-turbo-mflux-q4") == "qwen-image-2.1-turbo"
    with pytest.raises(NotIdentified) as info:
        identify_by_name("z-image-turbo-controlnet-union-2.1-q4")
    assert "ControlNet" in info.value.reason and info.value.unsupported
    # A link's target name counts too, and a ControlNet anywhere wins over a base name elsewhere.
    with pytest.raises(NotIdentified, match="ControlNet"):
        identify_by_name("my-z-image-turbo", "Z-Image-Turbo-Fun-Controlnet-Union-2.1")
    assert identify_by_name("heretic", "Qwen-Image-2.1-Heretic-mlx-4bit") == "qwen-image-2.1"
    with pytest.raises(NotIdentified) as info:
        identify_by_name("my-flux-finetune")
    assert info.value.reason == "Based on FLUX, which Qwartz doesn't support yet." and info.value.unsupported
    with pytest.raises(NotIdentified) as info:
        identify_by_name("mystery")
    assert not info.value.unsupported
    assert info.value.reason.startswith("Can't tell which model this is based on.")
    assert 'base = "qwen-image-2.1"' in info.value.reason


# Folders ------------------------------------------------------------------------------------------------


def add_marker(folder: Path, name: str = "x.safetensors.abc.incomplete", data: bytes = b"", age: float = 0.0) -> Path:
    marker = folder / ".cache" / "huggingface" / "download" / name
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_bytes(data)
    if age:
        then = time.time() - age
        os.utime(marker, (then, then))
    return marker


def test_inspect_folder_chat_complete(tmp_path):
    folder = make_chat_folder(tmp_path)
    (folder / ".cache").mkdir()
    (folder / ".cache" / "big").write_bytes(b"c" * 5000)  # hidden: not part of the size
    info = inspect_folder(folder)
    assert (info.kind, info.complete, info.missing, info.problem) == ("chat", True, (), None)
    assert info.model_type == "llama"
    assert info.record is None
    config_size = (folder / "config.json").stat().st_size
    index_size = (folder / "model.safetensors.index.json").stat().st_size
    assert info.size_bytes == 2000 + config_size + index_size


def test_inspect_folder_chat_missing_shard(tmp_path):
    folder = make_chat_folder(tmp_path, missing=(2,))
    info = inspect_folder(folder)
    assert info.kind == "chat"
    assert info.complete is False
    assert info.missing == ("model-00002-of-00002.safetensors",)
    assert info.problem == "Incomplete: 1 file missing (interrupted download?)"
    two = inspect_folder(make_chat_folder(tmp_path, "two", shards=3, missing=(1, 3)))
    assert two.problem == "Incomplete: 2 files missing (interrupted download?)"


def test_a_single_model_safetensors_needs_no_index(tmp_path):
    folder = tmp_path / "single"
    folder.mkdir()
    (folder / "config.json").write_text('{"model_type": "phi3"}')
    (folder / "model.safetensors").write_bytes(b"w")
    info = inspect_folder(folder)
    assert (info.kind, info.complete, info.problem) == ("chat", True, None)


def test_shard_names_count_without_an_index(tmp_path):
    # An xet download cut short before the index arrived: its stale markers are ignored, so the names decide.
    folder = tmp_path / "no-index"
    folder.mkdir()
    (folder / "config.json").write_text('{"model_type": "llama"}')
    (folder / "model-00001-of-00003.safetensors").write_bytes(b"w")
    info = inspect_folder(folder)
    assert (info.kind, info.complete) == ("chat", False)
    assert info.missing == ("model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors")
    assert info.problem == "Incomplete: 2 files missing (interrupted download?)"
    # Every shard there: mlx-lm never reads the index, so the folder loads.
    for i in (2, 3):
        (folder / f"model-{i:05d}-of-00003.safetensors").write_bytes(b"w")
    assert (inspect_folder(folder).complete, inspect_folder(folder).problem) == (True, None)
    # A truncated index is no index.
    (folder / "model-00003-of-00003.safetensors").unlink()
    (folder / "model.safetensors.index.json").write_text('{"weight_map": {"a": "model-0000')
    assert inspect_folder(folder).missing == ("model-00003-of-00003.safetensors",)
    # An image component the same way; mflux's own shard names (0.safetensors) carry no count.
    image = make_model_folder(tmp_path, "qwen-image-2.1-no-index")
    encoder = image / "text_encoder"
    (encoder / "model.safetensors.index.json").unlink()
    (encoder / "0.safetensors").unlink()
    (encoder / "model-00002-of-00002.safetensors").write_bytes(b"w")
    info = inspect_folder(image)
    assert (info.kind, info.missing) == ("image", ("text_encoder/model-00001-of-00002.safetensors",))
    (image / "vae" / "model.safetensors.index.json").unlink()
    assert inspect_folder(image).missing == ("text_encoder/model-00001-of-00002.safetensors",)


def test_inspect_folder_skips_what_it_cannot_read(tmp_path):
    folder = make_chat_folder(tmp_path)
    add_marker(folder)
    cache = folder / ".cache"
    cache.chmod(0o000)  # the folder reads fine; its download cache can't be searched
    try:
        info = inspect_folder(folder)
    finally:
        cache.chmod(0o755)
    assert (info.kind, info.missing) == ("chat", ())
    # A folder that can be listed but not searched.
    image = make_model_folder(tmp_path, "qwen-image-2.1-locked")
    image.chmod(0o600)
    try:
        info = inspect_folder(image)
    finally:
        image.chmod(0o755)
    assert (info.kind, info.complete, info.size_bytes) == ("unknown", True, 0)
    # An index that names paths outside its folder is ignored, as mflux ignores it (weight_loader.py:242-245).
    odd = make_chat_folder(tmp_path, "odd")
    weight_map = {"a": "/etc/hosts", "b": "../elsewhere.safetensors", "c": "model-00001-of-00002.safetensors"}
    (odd / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    assert (inspect_folder(odd).complete, inspect_folder(odd).missing) == (True, ())
    component = make_model_folder(tmp_path, "qwen-image-2.1-odd")
    (component / "vae" / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "/etc/hosts"}}))
    assert inspect_folder(component).missing == ()
    # A config.json nested past the parser's recursion limit is unreadable, not an error.
    (odd / "config.json").write_text("[" * 100_000)
    assert inspect_folder(odd).kind == "unknown"


def test_incomplete_markers_make_a_folder_incomplete(tmp_path):
    folder = make_chat_folder(tmp_path)
    add_marker(folder)
    info = inspect_folder(folder)
    assert info.complete is False
    assert info.problem == "Incomplete: 1 file still downloading or interrupted."
    add_marker(folder, "sub/y.safetensors.def.incomplete", data=b"partial")  # at any depth
    assert inspect_folder(folder).problem == "Incomplete: 2 files still downloading or interrupted."
    # Markers decide for image folders too.
    image = make_model_folder(tmp_path, "qwen-image-2.1-x")
    add_marker(image)
    assert inspect_folder(image).complete is False


def test_old_empty_marker_is_ignored_only_while_no_lock_is_held(tmp_path):
    folder = make_chat_folder(tmp_path)
    add_marker(folder, age=2 * 3600)
    lock = folder / ".cache" / "huggingface" / "download" / "x.safetensors.lock"
    info = inspect_folder(folder)
    assert (info.complete, info.problem) == (True, None)
    assert not lock.exists()  # the probe never creates a .lock
    lock.write_bytes(b"")
    assert inspect_folder(folder).complete is True  # a lock nobody holds
    with flock_held_by_another_process(lock, "LOCK_EX"):  # huggingface_hub's filelock (_native/_unix.py:72)
        info = inspect_folder(folder)
        assert info.complete is False
        assert info.problem == "Incomplete: 1 file still downloading or interrupted."
    assert inspect_folder(folder).complete is True
    # Only an empty marker can be a leftover; an old one with bytes in it still counts.
    add_marker(folder, "z.safetensors.abc.incomplete", data=b"half", age=2 * 3600)
    assert inspect_folder(folder).complete is False


def test_another_scanners_probe_is_not_a_live_download(tmp_path):
    # Another scan probing the same .lock at the same moment (a shared flock) mustn't make a stale marker count.
    folder = make_chat_folder(tmp_path)
    add_marker(folder, age=2 * 3600)
    lock = folder / ".cache" / "huggingface" / "download" / "x.safetensors.lock"
    lock.write_bytes(b"")
    with flock_held_by_another_process(lock, "LOCK_SH"):
        info = inspect_folder(folder)
        assert (info.complete, info.problem) == (True, None)
        assert catalog.lock_held(lock) is False


def test_chat_folder_without_model_safetensors_cannot_load(tmp_path):
    folder = tmp_path / "old-layout"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (folder / "weights.00.safetensors").write_bytes(b"w")
    info = inspect_folder(folder)
    assert info.kind == "chat"
    assert info.problem == NO_WEIGHTS
    assert info.missing == ()


def test_a_chat_folder_with_a_model_file_key_cannot_load(tmp_path):
    folder = make_chat_folder(tmp_path, "custom-arch")
    config = json.loads((folder / "config.json").read_text())
    (folder / "config.json").write_text(json.dumps({**config, "model_file": "arch.py"}))
    info = inspect_folder(folder)
    assert (info.kind, info.complete, info.problem) == ("chat", True, MODEL_FILE)
    # An incomplete download says so first, as the chat worker's load checks completeness first.
    (folder / "model-00002-of-00002.safetensors").unlink()
    assert inspect_folder(folder).problem == "Incomplete: 1 file missing (interrupted download?)"
    # A null model_file is no model_file.
    (folder / "model-00002-of-00002.safetensors").write_bytes(b"w" * 1000)
    (folder / "config.json").write_text(json.dumps({**config, "model_file": None}))
    assert inspect_folder(folder).problem is None


def test_inspect_folder_image_uses_component_indexes(tmp_path):
    complete = inspect_folder(make_model_folder(tmp_path, "qwen-image-2.1-ok"))  # empty weight maps name nothing
    assert (complete.kind, complete.complete, complete.problem, complete.model_type) == ("image", True, None, None)
    assert complete.size_bytes > 300
    folder = make_model_folder(tmp_path, "qwen-image-2.1-half")
    index = {"metadata": {"quantization_level": "4"}, "weight_map": {"a": "0.safetensors", "b": "1.safetensors"}}
    (folder / "transformer" / "model.safetensors.index.json").write_text(json.dumps(index))
    info = inspect_folder(folder)
    assert info.kind == "image"
    assert info.complete is False
    assert info.missing == ("transformer/1.safetensors",)
    assert info.problem == "Incomplete: 1 file missing (interrupted download?)"


def test_folder_that_is_neither_is_unknown(tmp_path):
    novae = make_model_folder(tmp_path, "qwen-image-2.1-novae", components=("transformer", "text_encoder"))
    info = inspect_folder(novae)
    assert (info.kind, info.complete, info.problem) == ("unknown", True, None)
    whisper = tmp_path / "whisper"
    whisper.mkdir()
    (whisper / "config.json").write_text('{"model_type": "whisper"}')
    (whisper / "weights.npz").write_bytes(b"w")
    info = inspect_folder(whisper)
    assert (info.kind, info.model_type) == ("unknown", "whisper")


def test_install_record_sets_kind(tmp_path):
    # mflux's component layout, and a name that reads as an image model; the record says chat.
    folder = make_model_folder(tmp_path, "qwen-image-2.1-lookalike")
    record = {"status": "complete", "repo": "a/b", "sha": "0" * 40, "kind": "chat", "base": "llama"}
    (folder / INSTALL_RECORD).write_text(json.dumps(record))
    info = inspect_folder(folder)
    assert info.kind == "chat"
    assert info.record == record
    # Only a complete record decides; an install still running doesn't.
    (folder / INSTALL_RECORD).write_text(json.dumps({**record, "status": "installing"}))
    assert inspect_folder(folder).kind == "image"
    # A complete record that says image makes a folder without the layout an image folder.
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / INSTALL_RECORD).write_text(json.dumps({**record, "kind": "image"}))
    assert inspect_folder(plain).kind == "image"
    # An unreadable record is no record.
    (plain / INSTALL_RECORD).write_text("{not json")
    assert inspect_folder(plain).record is None
    assert INSTALL_RECORD == ".qwartz-install.json"


def test_inspect_folder_through_a_symlink(tmp_path):
    target = make_chat_folder(tmp_path / "elsewhere")
    link = tmp_path / "link"
    link.symlink_to(target)
    info = inspect_folder(link)
    assert (info.kind, info.complete) == ("chat", True)
    assert info.size_bytes == inspect_folder(target).size_bytes > 0


def test_fit_label_thresholds_16gb():
    ram, working_set = 16 * GIB, 12_700_000_000
    assert fit_label("chat", 5_040_000_000, ram, working_set) == "fits"
    assert fit_label("chat", 9_000_000_000, ram, working_set) == "tight"
    assert fit_label("chat", 13_000_000_000, ram, working_set) == "too_big"
    assert fit_label("check", 5_040_000_000, ram, working_set) == "fits"
    assert fit_label("image", 0, ram, working_set, peak_gb=15.0) == "too_big"
    assert fit_label("image", 0, ram, working_set, peak_gb=6.6) == "fits"
    # PROTOCOL: null for an image whose base is unknown, and for anything Qwartz can't run.
    assert fit_label("image", 5_000_000_000, ram, working_set) is None
    assert fit_label("unsupported", 1, ram, working_set) is None


def test_catalog_has_no_heavy_imports():
    tree = ast.parse(Path(catalog.__file__).read_text())
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    heavy = {name for name in imported if name.split(".")[0] in ("mlx", "mflux", "mlx_lm", "transformers", "torch")}
    assert heavy == set()
