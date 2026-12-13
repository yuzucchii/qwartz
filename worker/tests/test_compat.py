"""Model folders whose configs use newer key names than mflux 0.24 reads (RECON §15)."""

from __future__ import annotations

import json
from pathlib import Path

from qwartz import compat

NEW_TEXT_CONFIG = {
    "hidden_size": 8,
    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [24, 20, 20], "rope_theta": 5000000, "rope_type": "default"},
}
OLD_TEXT_CONFIG = {
    "hidden_size": 8,
    "rope_scaling": {"mrope_interleaved": True, "mrope_section": [24, 20, 20], "rope_type": "default"},
    "rope_theta": 5000000,
}


def make_folder(root: Path, text_config: dict) -> Path:
    folder = root / "My Model"
    for component in ("transformer", "text_encoder", "vae", "processor", ".cache"):
        (folder / component).mkdir(parents=True)
    (folder / "transformer" / "config.json").write_text(json.dumps({"num_layers": 2}))
    (folder / "transformer" / "0.safetensors").write_bytes(b"t" * 10)
    (folder / "text_encoder" / "config.json").write_text(json.dumps({"text_config": text_config, "vision_config": {"depth": 2}}))
    (folder / "text_encoder" / "0.safetensors").write_bytes(b"e" * 10)
    (folder / "vae" / "config.json").write_text("{}")
    (folder / "processor" / "tokenizer.json").write_text("{}")
    (folder / ".cache" / "huggingface.lock").write_text("")
    (folder / "README.md").write_text("hello")
    return folder


def test_new_rope_keys_are_translated_in_a_mirror(tmp_path):
    folder = make_folder(tmp_path, NEW_TEXT_CONFIG)
    original = (folder / "text_encoder" / "config.json").read_bytes()
    mirror = compat.prepare(folder, tmp_path / "compat")

    assert mirror != folder and mirror.parent == tmp_path / "compat"
    text = json.loads((mirror / "text_encoder" / "config.json").read_text())["text_config"]
    assert text["rope_scaling"] == {"mrope_interleaved": True, "mrope_section": [24, 20, 20], "rope_type": "default"}
    assert text["rope_theta"] == 5000000
    assert text["rope_parameters"] == NEW_TEXT_CONFIG["rope_parameters"], "the new keys stay for newer readers"
    # Everything else points back at the original files; nothing is copied.
    for relative in ("transformer/0.safetensors", "transformer/config.json", "text_encoder/0.safetensors", "processor/tokenizer.json"):
        assert (mirror / relative).is_symlink()
        assert (mirror / relative).resolve() == (folder / relative).resolve()
    assert not (mirror / ".cache").exists(), "hidden entries aren't mirrored"
    assert (folder / "text_encoder" / "config.json").read_bytes() == original, "the model folder is never written"


def test_a_folder_mflux_can_read_is_used_as_is(tmp_path):
    folder = make_folder(tmp_path, OLD_TEXT_CONFIG)
    assert compat.prepare(folder, tmp_path / "compat") == folder
    assert not (tmp_path / "compat").exists()


def test_existing_old_keys_win(tmp_path):
    both = {**OLD_TEXT_CONFIG, "rope_parameters": {"mrope_section": [1, 1, 1], "rope_theta": 1}}
    folder = make_folder(tmp_path, both)
    assert compat.prepare(folder, tmp_path / "compat") == folder


def test_the_mirror_follows_the_folder(tmp_path):
    folder = make_folder(tmp_path, NEW_TEXT_CONFIG)
    mirror = compat.prepare(folder, tmp_path / "compat")
    (folder / "transformer" / "1.safetensors").write_bytes(b"t")
    (folder / "README.md").unlink()
    assert compat.prepare(folder, tmp_path / "compat") == mirror
    assert (mirror / "transformer" / "1.safetensors").is_symlink()
    assert not (mirror / "README.md").exists() and not (mirror / "README.md").is_symlink()


def test_two_folders_with_the_same_name_get_separate_mirrors(tmp_path):
    a = make_folder(tmp_path / "a", NEW_TEXT_CONFIG)
    b = make_folder(tmp_path / "b", NEW_TEXT_CONFIG)
    assert compat.prepare(a, tmp_path / "compat") != compat.prepare(b, tmp_path / "compat")


def test_a_broken_config_is_left_for_mflux_to_report(tmp_path):
    folder = make_folder(tmp_path, NEW_TEXT_CONFIG)
    (folder / "text_encoder" / "config.json").write_text("{not json")
    assert compat.prepare(folder, tmp_path / "compat") == folder


def test_translate_handles_nested_and_top_level_configs():
    config = {"rope_parameters": {"rope_theta": 10.0, "rope_type": "axial"}, "text_config": dict(NEW_TEXT_CONFIG)}
    fixed = compat.translate(config)
    assert fixed is not None
    assert fixed["rope_scaling"] == {"rope_type": "axial"} and fixed["rope_theta"] == 10.0
    assert fixed["text_config"]["rope_theta"] == 5000000
    assert "rope_scaling" not in config["text_config"], "the input isn't changed"
    assert compat.translate({"text_config": OLD_TEXT_CONFIG}) is None
