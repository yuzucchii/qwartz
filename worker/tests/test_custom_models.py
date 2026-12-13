"""Custom models: folders dropped into the models folder become models, or say why they can't."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import make_chat_folder, make_model_folder

from qwartz import registry
from qwartz.catalog import INSTALL_RECORD
from qwartz.registry import default_models_dir, scan_custom


def usable(models_dir: Path) -> dict[str, registry.ModelSpec]:
    specs, problems = scan_custom(models_dir)
    assert problems == [], problems
    return {spec.key: spec for spec in specs}


def problem_for(models_dir: Path, name: str) -> str:
    specs, problems = scan_custom(models_dir)
    assert specs == []
    (entry,) = [p for p in problems if p.name == name]
    return entry.problem


def test_missing_folder_is_empty(tmp_path):
    assert scan_custom(tmp_path / "nope") == ([], [])
    assert scan_custom(None) == ([], [])


def test_name_detection(models_dir):
    make_model_folder(models_dir, "Qwen-Image-2.1-Heretic-mlx-4bit")
    make_model_folder(models_dir, "my_qwen-image-2.1-turbo")
    make_model_folder(models_dir, "z-image-turbo finetune")
    specs = usable(models_dir)
    assert specs["custom:Qwen-Image-2.1-Heretic-mlx-4bit"].base == "qwen-image-2.1"
    assert specs["custom:my_qwen-image-2.1-turbo"].base == "qwen-image-2.1-turbo"
    assert specs["custom:z-image-turbo finetune"].base == "z-image-turbo"
    assert specs["custom:z-image-turbo finetune"].label == "z-image-turbo finetune"


def test_toml_overrides_name_and_label(models_dir):
    make_model_folder(models_dir, "qwen-image-2.1-x", files={"qwartz.toml": 'base = "z-image-turbo"\nlabel = "Mine"\n'})
    spec = usable(models_dir)["custom:qwen-image-2.1-x"]
    assert (spec.base, spec.label, spec.family) == ("z-image-turbo", "Mine", "z_image")


def test_mflux_model_json(models_dir):
    make_model_folder(models_dir, "saved-a", files={"mflux_model.json": json.dumps({"base_model": "qwen-image-2.1-turbo"})})
    make_model_folder(
        models_dir, "saved-b", files={"mflux_model.json": json.dumps({"base_model": None, "model_name": "z-image-turbo"})}
    )
    specs = usable(models_dir)
    assert specs["custom:saved-a"].base == "qwen-image-2.1-turbo"
    assert specs["custom:saved-b"].base == "z-image-turbo"


def test_controlnet_saves_are_unusable(models_dir):
    # mflux-save of a built-in model records its registry key as model_name and no base_model
    # (mflux 0.24.0, saved_model_info.py); a ControlNet key must not pass for the plain Turbo model.
    info = {"model_name": "qwen-image-2.1-turbo-controlnet-union", "base_model": None}
    make_model_folder(models_dir, "saved-controlnet", files={"mflux_model.json": json.dumps(info)})
    assert "qwen-image-2.1-turbo-controlnet-union" in problem_for(models_dir, "saved-controlnet")


def test_controlnet_names_are_unusable(models_dir):
    make_model_folder(models_dir, "z-image-turbo-controlnet-union-2.1-q4")
    assert "ControlNet" in problem_for(models_dir, "z-image-turbo-controlnet-union-2.1-q4")


@pytest.mark.parametrize("name", ["qwen-image-2.1-turbo-ControlNetUnion", "z_image_turbo_control_net"])
def test_controlnet_spellings_are_unusable(models_dir, name):
    make_model_folder(models_dir, name)
    assert "ControlNet" in problem_for(models_dir, name)


def test_a_link_to_a_controlnet_folder_is_unusable(models_dir, tmp_path):
    target = make_model_folder(tmp_path / "elsewhere", "Z-Image-Turbo-Fun-Controlnet-Union-2.1")
    (models_dir / "my-z-image-turbo").symlink_to(target)
    assert "ControlNet" in problem_for(models_dir, "my-z-image-turbo")


@pytest.mark.parametrize(("model_name", "base"), [("Qwen-Image-2.1-Turbo", "qwen-image-2.1-turbo"), ("zimage-turbo", "z-image-turbo")])
def test_known_model_names_in_other_spellings_are_usable(models_dir, model_name, base):
    make_model_folder(models_dir, "saved", files={"mflux_model.json": json.dumps({"model_name": model_name})})
    assert usable(models_dir)["custom:saved"].base == base


def test_custom_spec_copies_base_rules(models_dir):
    folder = make_model_folder(models_dir, "Qwen-Image-2.1-Heretic-mlx-4bit")
    spec = usable(models_dir)["custom:Qwen-Image-2.1-Heretic-mlx-4bit"]
    base = registry.MODELS["qwen-image-2.1"]
    for field in ("family", "mflux_config", "size_multiple", "min_size", "max_size", "modes", "default_steps", "guidance", "rgba"):
        assert getattr(spec, field) == getattr(base, field), field
    assert spec.custom is True
    (checkpoint,) = spec.checkpoints
    assert checkpoint.is_local and checkpoint.custom
    assert checkpoint.repo == str(folder.resolve())
    assert checkpoint.bits == 4
    assert checkpoint.size_bytes == 300  # three 100-byte shards
    assert spec.to_json(lambda c: True)["custom"] is True
    assert registry.MODELS["z-image-turbo"].to_json(lambda c: False)["base"] is None


@pytest.mark.parametrize(
    ("name", "kwargs", "expected"),
    [
        ("mystery", {}, ["Can't tell which model this is based on", 'base = "qwen-image-2.1"']),
        ("z-image-base", {}, ["Z-Image (base)", "doesn't support yet"]),
        ("my-flux-finetune", {}, ["FLUX", "doesn't support yet"]),
        ("qwen-image-2.1-novae", {"components": ("transformer", "text_encoder")}, ["Missing weights in: vae"]),
        ("tomlfoo", {"files": {"qwartz.toml": 'base = "foo"\n'}}, ["isn't a model Qwartz knows", "z-image-turbo"]),
        ("tomlbad", {"files": {"qwartz.toml": "base = \n"}}, ["qwartz.toml"]),
        ("tomllist", {"files": {"qwartz.toml": 'base = ["qwen-image-2.1"]\n'}}, ["qwartz.toml", 'base = "qwen-image-2.1"']),
        ("tomltable", {"files": {"qwartz.toml": '[base]\nname = "qwen-image-2.1"\n'}}, ["qwartz.toml", 'base = "qwen-image-2.1"']),
    ],
)
def test_problems(models_dir, name, kwargs, expected):
    make_model_folder(models_dir, name, **kwargs)
    problem = problem_for(models_dir, name)
    for text in expected:
        assert text in problem


def test_symlinks(models_dir, tmp_path):
    target = make_model_folder(tmp_path / "elsewhere", "Qwen-Image-2.1-Heretic-mlx-4bit")
    (models_dir / "heretic").symlink_to(target)
    (models_dir / "gone").symlink_to(tmp_path / "does-not-exist")
    specs, problems = scan_custom(models_dir)
    (spec,) = specs
    assert spec.key == "custom:heretic" and spec.base == "qwen-image-2.1"
    assert spec.checkpoints[0].repo == str(target.resolve())
    (gone,) = problems
    assert gone.name == "gone" and "points to a missing folder" in gone.problem


def test_hidden_and_files_ignored(models_dir):
    (models_dir / ".cache").mkdir()
    (models_dir / "notes.txt").write_text("hello")
    assert scan_custom(models_dir) == ([], [])


def test_unreadable_entry_is_reported_not_raised(models_dir):
    folder = make_model_folder(models_dir, "qwen-image-2.1-locked")
    folder.chmod(0)
    try:
        specs, problems = scan_custom(models_dir)
    finally:
        folder.chmod(0o755)
    assert specs == []
    assert problems[0].name == "qwen-image-2.1-locked"


def test_default_models_dir():
    assert default_models_dir({"XDG_CONFIG_HOME": "/x"}) == Path("/x/qwartz/models")
    assert default_models_dir({}) == Path.home() / ".config/qwartz/models"
    assert default_models_dir({"XDG_CONFIG_HOME": "relative"}) == Path.home() / ".config/qwartz/models"


def test_get_model_finds_custom_keys(models_dir):
    make_model_folder(models_dir, "my_qwen-image-2.1-turbo")
    assert registry.get_model("custom:my_qwen-image-2.1-turbo", models_dir=models_dir).base == "qwen-image-2.1-turbo"
    with pytest.raises(registry.ProtocolError, match="custom:nothing"):
        registry.get_model("custom:nothing", models_dir=models_dir)


def test_custom_checkpoint_rules(models_dir):
    folder = make_model_folder(models_dir, "my_qwen-image-2.1-turbo")
    spec = registry.get_model("custom:my_qwen-image-2.1-turbo", models_dir=models_dir)
    assert spec.checkpoint_for(None).repo == str(folder.resolve())
    assert spec.checkpoint_for(str(folder.resolve())).repo == str(folder.resolve())
    with pytest.raises(registry.ProtocolError, match="its own folder"):
        spec.checkpoint_for("someone/else")


def test_odd_index_metadata_only_loses_the_bits(models_dir):
    folder = make_model_folder(models_dir, "qwen-image-2.1-odd")
    index = folder / "transformer" / "model.safetensors.index.json"
    index.write_text('{"metadata": {"quantization_level": Infinity}, "weight_map": {}}')
    spec = usable(models_dir)["custom:qwen-image-2.1-odd"]
    assert spec.checkpoints[0].bits is None


def test_an_unexpected_error_marks_only_that_folder_unusable(models_dir, monkeypatch):
    make_model_folder(models_dir, "qwen-image-2.1-good")
    make_model_folder(models_dir, "qwen-image-2.1-cursed")
    real = registry._custom_spec

    def flaky(entry):
        if entry.name.endswith("cursed"):
            raise RuntimeError("something nobody planned for")
        return real(entry)

    monkeypatch.setattr(registry, "_custom_spec", flaky)
    specs, problems = scan_custom(models_dir)
    assert [s.key for s in specs] == ["custom:qwen-image-2.1-good"]
    (problem,) = problems
    assert problem.name == "qwen-image-2.1-cursed" and "something nobody planned for" in problem.problem


def test_an_unreadable_component_folder_says_so(models_dir):
    folder = make_model_folder(models_dir, "qwen-image-2.1-locked")
    (folder / "vae").chmod(0)
    try:
        problem = problem_for(models_dir, "qwen-image-2.1-locked")
    finally:
        (folder / "vae").chmod(0o755)
    assert "can't read" in problem and "vae" in problem
    assert "Missing weights" not in problem


def add_marker(folder: Path, name: str = "transformer/0.safetensors.abc.incomplete") -> None:
    marker = folder / ".cache" / "huggingface" / "download" / name
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_bytes(b"partial")


def test_chat_folders_are_not_listed_unusable(models_dir):
    # The two default chat models as hf download leaves them, beside an image model: chat folders belong to
    # the chat worker, so the image scan neither lists them nor calls them unusable.
    make_model_folder(models_dir, "Qwen-Image-2.1-Heretic-mlx-4bit")
    make_chat_folder(models_dir, "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit", model_type="qwen3_5")
    make_chat_folder(models_dir, "phi_3_5_mini_instruct_4bit", shards=1, model_type="phi3")
    # Chat folders that can't load yet are the chat side's to report too (the hub helper's chat_unusable).
    make_chat_folder(models_dir, "half-chat", missing=(2,))
    old_layout = models_dir / "old-layout"
    old_layout.mkdir()
    (old_layout / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (old_layout / "weights.00.safetensors").write_bytes(b"w")
    # A complete install record that says chat decides, even over mflux's layout and an image model's name.
    record = {"status": "complete", "repo": "a/b", "sha": "0" * 40, "kind": "chat", "base": "llama"}
    make_model_folder(models_dir, "qwen-image-2.1-lookalike", files={INSTALL_RECORD: json.dumps(record)})
    specs, problems = scan_custom(models_dir)
    assert [spec.key for spec in specs] == ["custom:Qwen-Image-2.1-Heretic-mlx-4bit"]
    assert problems == []


def test_half_downloaded_image_folder_is_unusable(tmp_path):
    marked = tmp_path / "marked"
    add_marker(make_model_folder(marked, "Qwen-Image-2.1-Heretic-mlx-4bit"))
    assert problem_for(marked, "Qwen-Image-2.1-Heretic-mlx-4bit") == "Incomplete: 1 file still downloading or interrupted."
    # A shard its component's index names never arrived (a copy cut short, no download cache left).
    short = tmp_path / "short"
    folder = make_model_folder(short, "qwen-image-2.1-turbo-copy")
    index = {"metadata": {"quantization_level": "4"}, "weight_map": {"a": "0.safetensors", "b": "1.safetensors"}}
    (folder / "transformer" / "model.safetensors.index.json").write_text(json.dumps(index))
    assert problem_for(short, "qwen-image-2.1-turbo-copy") == "Incomplete: 1 file missing (interrupted download?)"
    # A download still landing whose folder isn't recognisable yet says so too, instead of "can't tell".
    landing = tmp_path / "landing"
    (landing / "some-download" / "transformer").mkdir(parents=True)
    add_marker(landing / "some-download")
    assert problem_for(landing, "some-download") == "Incomplete: 1 file still downloading or interrupted."
    # Once complete, the same folder is usable.
    (folder / "transformer" / "1.safetensors").write_bytes(b"x" * 100)
    assert usable(short)["custom:qwen-image-2.1-turbo-copy"].base == "qwen-image-2.1-turbo"


def test_models_json_has_memory_figures(models_dir):
    assert registry.MODELS["z-image-turbo"].to_json(lambda c: False)["peak_gb"] == 6.6
    figures = {key: spec.to_json(lambda c: False) for key, spec in registry.MODELS.items()}
    assert {key: (j["resident_gb"], j["peak_gb"]) for key, j in figures.items()} == {
        "z-image-turbo": (2.3, 6.6),
        "qwen-image-2.1-turbo": (10.0, 15.0),
        "qwen-image-2.1": (10.3, 15.0),
    }
    # A custom model has its base's figures (PROTOCOL, models).
    make_model_folder(models_dir, "Qwen-Image-2.1-Heretic-mlx-4bit")
    spec = usable(models_dir)["custom:Qwen-Image-2.1-Heretic-mlx-4bit"].to_json(lambda c: True)
    assert (spec["resident_gb"], spec["peak_gb"]) == (10.3, 15.0)


def test_install_record_names_the_base(models_dir):
    # A complete record's base comes after qwartz.toml and mflux_model.json, and before the folder name.
    record = {"status": "complete", "repo": "someone/my-diffusion-q4", "sha": "0" * 40, "kind": "image", "base": "z-image-turbo"}
    make_model_folder(models_dir, "my-diffusion-q4", files={INSTALL_RECORD: json.dumps(record)})
    make_model_folder(models_dir, "qwen-image-2.1-renamed", files={INSTALL_RECORD: json.dumps(record)})
    toml = {INSTALL_RECORD: json.dumps(record), "qwartz.toml": 'base = "qwen-image-2.1"\n'}
    make_model_folder(models_dir, "with-toml", files=toml)
    specs = usable(models_dir)
    assert specs["custom:my-diffusion-q4"].base == "z-image-turbo"
    assert specs["custom:qwen-image-2.1-renamed"].base == "z-image-turbo"
    assert specs["custom:with-toml"].base == "qwen-image-2.1"


def test_an_install_record_without_a_known_base_says_why(tmp_path):
    record = {"status": "complete", "repo": "someone/thing", "sha": "0" * 40, "kind": "image", "base": None}
    # No base in the record (the classifier couldn't name one): the name decides, as before.
    unnamed = tmp_path / "unnamed"
    make_model_folder(unnamed, "thing", files={INSTALL_RECORD: json.dumps(record)})
    assert "Can't tell which model this is based on" in problem_for(unnamed, "thing")
    # An install still running doesn't count.
    running = tmp_path / "running"
    installing = {**record, "status": "installing", "base": "z-image-turbo"}
    make_model_folder(running, "thing", files={INSTALL_RECORD: json.dumps(installing)})
    assert "Can't tell which model this is based on" in problem_for(running, "thing")
    # A base this version of Qwartz doesn't have.
    unknown = tmp_path / "unknown"
    make_model_folder(unknown, "thing", files={INSTALL_RECORD: json.dumps({**record, "base": "flux2-klein"})})
    assert problem_for(unknown, "thing") == "Based on flux2-klein, which Qwartz doesn't support yet."


def test_a_language_model_mlx_lm_cannot_run_says_so(models_dir):
    # A config.json model_type mlx-lm doesn't implement, no mflux layout: catalog's reason, not an image base.
    nonesuch = models_dir / "nonesuch-7b"
    nonesuch.mkdir()
    (nonesuch / "config.json").write_text(json.dumps({"model_type": "nonesuch"}))
    (nonesuch / "model.safetensors").write_bytes(b"w")
    problem = problem_for(models_dir, "nonesuch-7b")
    assert problem.startswith("mlx-lm ")
    assert problem.endswith(" doesn't support model type 'nonesuch'.")
    # Even with an image model's name: a folder with no component folder can't be one.
    (models_dir / "nonesuch-7b").rename(models_dir / "qwen-image-2.1-nonesuch")
    assert problem_for(models_dir, "qwen-image-2.1-nonesuch") == problem
    # Some of mflux's layout makes it an image folder still: the image reasons apply.
    partial = make_model_folder(models_dir, "qwen-image-2.1-novae", components=("transformer", "text_encoder"))
    (partial / "config.json").write_text(json.dumps({"model_type": "nonesuch"}))
    specs, problems = scan_custom(models_dir)
    assert "Missing weights in: vae" in {p.name: p.problem for p in problems}["qwen-image-2.1-novae"]
