"""Custom models: folders dropped into the models folder become models, or say why they can't."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import make_model_folder

from qwartz import registry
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
