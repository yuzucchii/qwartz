"""Model registry entries and the per-model request rules."""

from __future__ import annotations

from dataclasses import replace

import pytest

from qwartz import registry
from qwartz.protocol import EditParams, ErrorCode, GenerateParams, ProtocolError

Z = registry.MODELS["z-image-turbo"]
QWEN_TURBO = registry.MODELS["qwen-image-2.1-turbo"]
QWEN_BASE = registry.MODELS["qwen-image-2.1"]


def gen(**overrides) -> GenerateParams:
    base = GenerateParams(
        prompt="a cat", negative_prompt=None, seed=1, steps=None, guidance=None, width=1024, height=1024,
        init_image=None, image_strength=None, scheduler=None, output_path="/tmp/q/a.png", preview_every=0,
    )  # fmt: skip
    return replace(base, **overrides)


def edit(**overrides) -> EditParams:
    base = EditParams(
        prompt="make it blue", negative_prompt=None, seed=1, steps=None, guidance=None, references=("/r.png",),
        mask_path=None, auto_mask=None, strength=1.0, output_resolution=1024, width=None, height=None,
        use_kv_cache=True, use_step_cache=False, enhance_prompt=False, verify=False, verify_retries=0,
        output_path="/tmp/q/e.png", preview_every=0,
    )  # fmt: skip
    return replace(base, **overrides)


def message(fn, spec, params) -> str:
    with pytest.raises(ProtocolError) as info:
        fn(spec, params)
    assert info.value.code == ErrorCode.BAD_REQUEST
    return info.value.message


class TestEntries:
    @pytest.mark.parametrize("spec", list(registry.MODELS.values()), ids=list(registry.MODELS))
    def test_default_checkpoint_is_pinned_quantized_and_sized(self, spec):
        checkpoint = spec.checkpoints[0]
        assert checkpoint.revision and len(checkpoint.revision) == 40
        assert checkpoint.bits == 4 and checkpoint.size_bytes > 0

    def test_priority_models_are_registered(self):
        assert {"z-image-turbo", "qwen-image-2.1-turbo", "qwen-image-2.1"} <= set(registry.MODELS)

    def test_unknown_model(self):
        with pytest.raises(ProtocolError) as info:
            registry.get_model("dream-lite")
        assert "Known models" in info.value.message

    def test_custom_checkpoint(self):
        checkpoint = Z.checkpoint_for("/Users/me/models/z-q3")
        assert checkpoint.custom and checkpoint.is_local and checkpoint.revision is None


class TestGenerateRules:
    def test_defaults_pass(self):
        for spec in registry.MODELS.values():
            registry.check_generate(spec, gen())

    @pytest.mark.parametrize("spec, side", [(Z, 1000), (QWEN_TURBO, 1008), (QWEN_TURBO, 64), (Z, 2064)])
    def test_size_rules(self, spec, side):
        assert "width" in message(registry.check_generate, spec, gen(width=side))

    def test_qwen_accepts_multiples_of_32_and_z_image_multiples_of_16(self):
        registry.check_generate(QWEN_TURBO, gen(width=768, height=1344))
        registry.check_generate(Z, gen(width=784, height=1008))

    def test_turbo_models_reject_guidance_and_negative_prompts(self):
        for spec in (Z, QWEN_TURBO):
            assert "without guidance" in message(registry.check_generate, spec, gen(guidance=1.0))
            assert "negative prompt" in message(registry.check_generate, spec, gen(negative_prompt="blurry"))

    def test_qwen_base_takes_guidance_in_range(self):
        registry.check_generate(QWEN_BASE, gen(guidance=2.5, negative_prompt="blurry"))
        assert "guidance must be between" in message(registry.check_generate, QWEN_BASE, gen(guidance=0.5))

    def test_steps_bounds(self):
        assert "steps must be between 2" in message(registry.check_generate, QWEN_TURBO, gen(steps=1))
        registry.check_generate(Z, gen(steps=1))

    def test_image_strength_needs_init_image(self):
        assert "needs an init_image" in message(registry.check_generate, Z, gen(image_strength=0.5))

    @pytest.mark.parametrize("spec", [Z, QWEN_TURBO])
    def test_image_strength_must_stay_below_one(self, spec):
        assert "below 1" in message(registry.check_generate, spec, gen(init_image="/r.png", image_strength=1.0))
        registry.check_generate(spec, gen(init_image="/r.png", image_strength=0.0))
        registry.check_generate(spec, gen(init_image="/r.png", image_strength=0.99))

    def test_rgba_models_refuse_jpeg(self):
        assert "transparent" in message(registry.check_generate, QWEN_TURBO, gen(output_path="/tmp/q/a.jpg"))
        registry.check_generate(Z, gen(output_path="/tmp/q/a.jpg"))

    def test_only_the_default_scheduler(self):
        assert "scheduler" in message(registry.check_generate, QWEN_BASE, gen(scheduler="viggle_turbo"))


class TestEditRules:
    def test_z_image_cannot_edit(self):
        assert "cannot edit" in message(registry.check_edit, Z, edit())

    def test_qwen_edit_defaults_pass(self):
        registry.check_edit(QWEN_TURBO, edit())

    def test_reference_limit(self):
        many = tuple(f"/r{i}.png" for i in range(11))
        assert "at most 10" in message(registry.check_edit, QWEN_TURBO, edit(references=many))

    def test_width_and_height_go_together(self):
        assert "both width and height" in message(registry.check_edit, QWEN_TURBO, edit(width=1024))

    def test_step_cache_needs_kv_cache(self):
        assert "use_kv_cache" in message(registry.check_edit, QWEN_TURBO, edit(use_step_cache=True, use_kv_cache=False))

    def test_verify_retries_need_verify(self):
        assert "needs verify" in message(registry.check_edit, QWEN_TURBO, edit(verify_retries=2))

    def test_strength_must_be_above_zero(self):
        assert "above 0" in message(registry.check_edit, QWEN_TURBO, edit(strength=0.0))
        registry.check_edit(QWEN_TURBO, edit(strength=0.01))

    def test_output_resolution_multiple(self):
        assert "output_resolution" in message(registry.check_edit, QWEN_TURBO, edit(output_resolution=1000))
