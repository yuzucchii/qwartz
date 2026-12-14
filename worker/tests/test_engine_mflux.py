"""The real engine without weights: imports, wiring and error handling. Nothing is downloaded or loaded."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mflux")

from qwartz import downloads, registry  # noqa: E402
from qwartz.engine import Cancelled, JobContext  # noqa: E402
from qwartz.engine_mflux import MfluxEngine, _StepReporter  # noqa: E402
from qwartz.protocol import ErrorCode  # noqa: E402


@pytest.fixture(scope="module")
def engine() -> MfluxEngine:
    return MfluxEngine()


def test_every_registered_family_has_an_adapter(engine):
    for spec in registry.MODELS.values():
        family = engine._family(spec)
        patterns = family.weight_definition.get_download_patterns()
        assert any("transformer" in p for p in patterns)


def test_info_reports_versions_and_memory(engine):
    info = engine.info()
    assert info["engine"] == "mflux"
    assert info["mflux"] == "0.24.0"
    assert info["ram_gb"] > 0 and info["gpu_working_set_gb"] > 0
    assert set(engine.memory()) == {"mlx_active_gb", "mlx_cache_gb", "mlx_peak_gb"}


def test_nothing_is_cached_in_an_empty_cache(engine, tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(downloads, "MANIFEST_DIR", tmp_path / "manifests")
    for spec in registry.MODELS.values():
        assert not engine.is_cached(spec, spec.checkpoints[0])


@pytest.mark.parametrize(
    "error, code",
    [
        (MemoryError(), ErrorCode.OOM),
        (RuntimeError("[metal::malloc] Attempting to allocate 20000000000 bytes"), ErrorCode.OOM),
        (RuntimeError("[metal::Device] Resource limit (499000) exceeded."), ErrorCode.OOM),
        (FileNotFoundError("vae/config.json"), ErrorCode.MODEL_MISSING),
        (ValueError("something else"), None),
    ],
)
def test_classify_error(engine, error, code):
    assert engine.classify_error(error) == code


def test_generate_without_a_model_is_not_loaded(engine):
    ctx = JobContext("r1", lambda line: None, threading.Event())
    from qwartz.protocol import ProtocolError

    with pytest.raises(ProtocolError) as info:
        engine._require(ctx)
    assert info.value.code == ErrorCode.NOT_LOADED


def test_step_reporter_reports_steps_and_cancels_between_them(engine):
    import mlx.core as mx

    events, cancel = [], threading.Event()
    reporter = _StepReporter(engine)
    reporter.ctx = JobContext("r1", events.append, cancel)
    config = SimpleNamespace(num_inference_steps=4, init_time_step=0)
    latents = mx.zeros((1, 4))
    reporter.call_before_loop(seed=1, prompt="p", latents=latents, config=config, canny_image=None)
    reporter.call_in_loop(t=0, seed=1, prompt="p", latents=latents, config=config, time_steps=None)
    cancel.set()
    with pytest.raises(Cancelled) as info:
        reporter.call_in_loop(t=1, seed=1, prompt="p", latents=latents, config=config, time_steps=None)
    assert info.value.at_step == 2
    assert [b'"step":1' in e for e in events] == [True, False]


class _RecordingModel:
    """Stands in for a loaded mflux model: records generate_image kwargs and returns a tiny image."""

    def __init__(self):
        self.calls: list[dict] = []
        self.tiling_config = None

    def generate_image(self, **kwargs):
        from PIL import Image

        self.calls.append(kwargs)
        width, height = kwargs.get("width") or 64, kwargs.get("height") or 64

        class Generated:
            image = Image.new("RGB", (width, height))

            def save(self, path, export_json_metadata=False, overwrite=False):
                self.image.save(path)
                if export_json_metadata:
                    path.with_suffix(".metadata.json").write_text("{}")

        return Generated()


def _run(engine, spec, params, kind):
    model = _RecordingModel()
    engine._model, engine._spec = model, spec
    try:
        ctx = JobContext("r1", lambda line: None, threading.Event())
        result = getattr(engine, kind)(spec, params, ctx)
    finally:
        engine._model = engine._spec = None
    return model.calls[0], result


def _gen(tmp_path, **overrides):
    from dataclasses import replace

    from qwartz.protocol import GenerateParams

    base = GenerateParams(
        prompt="a cat", negative_prompt=None, seed=7, steps=None, guidance=None, width=768, height=512,
        init_image=None, image_strength=None, scheduler=None, output_path=str(tmp_path / "o.png"), preview_every=0,
    )  # fmt: skip
    return replace(base, **overrides)


def test_z_image_gets_explicit_steps_and_no_guidance(engine, tmp_path):
    kwargs, result = _run(engine, registry.MODELS["z-image-turbo"], _gen(tmp_path), "generate")
    assert kwargs == {"seed": 7, "prompt": "a cat", "num_inference_steps": 9, "width": 768, "height": 512}
    assert (result.width, result.height, result.seed) == (768, 512, 7)
    assert result.metadata_path == str(tmp_path / "o.metadata.json")


def test_z_image_img2img_passes_image_strength_through(engine, tmp_path):
    params = _gen(tmp_path, init_image="/in.png", image_strength=0.3)
    kwargs, _ = _run(engine, registry.MODELS["z-image-turbo"], params, "generate")
    assert kwargs["image_path"] == "/in.png" and kwargs["image_strength"] == 0.3


def test_z_image_img2img_defaults_to_mflux_strength(engine, tmp_path):
    kwargs, _ = _run(engine, registry.MODELS["z-image-turbo"], _gen(tmp_path, init_image="/in.png"), "generate")
    assert kwargs["image_strength"] == 0.4


def test_qwen_img2img_inverts_strength_into_an_edit(engine, tmp_path):
    params = _gen(tmp_path, init_image="/in.png", image_strength=0.3)
    kwargs, _ = _run(engine, registry.MODELS["qwen-image-2.1-turbo"], params, "generate")
    assert kwargs["image_paths"] == ["/in.png"]
    assert kwargs["strength"] == pytest.approx(0.7)
    assert kwargs["guidance"] == 1.0 and kwargs["num_inference_steps"] == 8


def test_qwen_text_to_image_has_no_references(engine, tmp_path):
    kwargs, _ = _run(engine, registry.MODELS["qwen-image-2.1-turbo"], _gen(tmp_path), "generate")
    assert "image_paths" not in kwargs and "strength" not in kwargs


def test_qwen_guidance_above_one_without_a_negative_prompt_sends_an_empty_one(engine, tmp_path):
    # mflux's QwenImage21Edit raises "Provide negative_prompt (which may be empty)" when guidance > 1 and the negative
    # prompt is None; its CLI defaults --negative-prompt to "". Seen on the user's Heretic folder (worker.log).
    kwargs, _ = _run(engine, registry.MODELS["qwen-image-2.1-turbo"], _gen(tmp_path, guidance=4.0), "generate")
    assert kwargs["guidance"] == 4.0 and kwargs["negative_prompt"] == ""


def test_qwen_guidance_one_leaves_the_negative_prompt_unset(engine, tmp_path):
    kwargs, _ = _run(engine, registry.MODELS["qwen-image-2.1-turbo"], _gen(tmp_path), "generate")
    assert kwargs["guidance"] == 1.0 and kwargs["negative_prompt"] is None


def test_qwen_keeps_a_given_negative_prompt(engine, tmp_path):
    params = _gen(tmp_path, guidance=4.0, negative_prompt="blurry")
    kwargs, _ = _run(engine, registry.MODELS["qwen-image-2.1-turbo"], params, "generate")
    assert kwargs["negative_prompt"] == "blurry"


def test_qwen_edit_with_guidance_above_one_sends_an_empty_negative_prompt(engine, tmp_path):
    from qwartz.protocol import EditParams

    params = EditParams(
        prompt="make it blue", negative_prompt=None, seed=3, steps=None, guidance=3.5, references=("/a.png",),
        mask_path=None, auto_mask=None, strength=1.0, output_resolution=768, width=None, height=None,
        use_kv_cache=True, use_step_cache=False, enhance_prompt=False, verify=False, verify_retries=0,
        output_path=str(tmp_path / "e.png"), preview_every=0,
    )  # fmt: skip
    kwargs, _ = _run(engine, registry.MODELS["qwen-image-2.1-turbo"], params, "edit")
    assert kwargs["guidance"] == 3.5 and kwargs["negative_prompt"] == ""


def test_qwen_edit_forwards_every_option(engine, tmp_path):
    from qwartz.protocol import EditParams

    params = EditParams(
        prompt="make it blue", negative_prompt=None, seed=3, steps=None, guidance=None, references=("/a.png", "/b.png"),
        mask_path=None, auto_mask="the shirt", strength=0.8, output_resolution=768, width=None, height=None,
        use_kv_cache=True, use_step_cache=False, enhance_prompt=False, verify=False, verify_retries=0,
        output_path=str(tmp_path / "e.png"), preview_every=0,
    )  # fmt: skip
    kwargs, _ = _run(engine, registry.MODELS["qwen-image-2.1-turbo"], params, "edit")
    assert kwargs["image_paths"] == ["/a.png", "/b.png"]
    assert kwargs["auto_mask"] == "the shirt" and kwargs["strength"] == 0.8
    assert kwargs["output_resolution"] == 768 and kwargs["num_inference_steps"] == 8


def test_a_local_folder_with_new_config_keys_loads_through_the_compat_mirror(engine, tmp_path, monkeypatch):
    import json
    from dataclasses import replace

    from qwartz import compat
    from qwartz.protocol import LoadParams

    folder = tmp_path / "Heretic"
    (folder / "text_encoder").mkdir(parents=True)
    (folder / "text_encoder" / "config.json").write_text(
        json.dumps({"text_config": {"rope_parameters": {"mrope_section": [24, 20, 20], "rope_theta": 5000000}}})
    )
    monkeypatch.setattr(compat, "COMPAT_DIR", tmp_path / "compat")
    built: list[dict] = []

    class Recorder:
        def __init__(self, **kwargs):
            built.append(kwargs)
            self.callbacks = SimpleNamespace(register=lambda obj: None)

    real = engine._family(registry.MODELS["qwen-image-2.1"])
    monkeypatch.setattr(engine, "_family", lambda spec: replace(real, model_class=Recorder))
    monkeypatch.setattr(engine, "_apply_memory_policy", lambda model, low_ram: None)
    spec = registry.MODELS["qwen-image-2.1"]
    checkpoint = replace(spec.checkpoints[0], repo=str(folder), revision=None, custom=True)
    params = LoadParams(model=spec.key, checkpoint=None, quantize=None, low_ram=True, compute_precision=None,
                        small_text_encoder=False, loras=())  # fmt: skip
    try:
        engine.load(spec, checkpoint, params, JobContext("r1", lambda line: None, threading.Event()))
    finally:
        engine._model = engine._spec = None
    model_path = Path(built[0]["model_path"])
    assert model_path.parent == tmp_path / "compat"
    text = json.loads((model_path / "text_encoder" / "config.json").read_text())["text_config"]
    assert text["rope_scaling"]["mrope_section"] == [24, 20, 20] and text["rope_theta"] == 5000000
