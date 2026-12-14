"""Encoding, decoding and syntactic validation of protocol messages."""

from __future__ import annotations

import json

import pytest

from qwartz.protocol import (
    EditParams,
    ErrorCode,
    GenerateParams,
    LoadParams,
    ProtocolError,
    Request,
    decode_request,
    encode_event,
    parse_params,
)


def request(cmd: str, **args) -> Request:
    return Request(id="7", cmd=cmd, args=args)


def generate_args(out, **overrides) -> dict:
    return {"prompt": "a cat", "seed": 1, "output_path": str(out / "a.png"), **overrides}


def rejected(fn, *args) -> ProtocolError:
    with pytest.raises(ProtocolError) as info:
        fn(*args)
    return info.value


class TestDecode:
    def test_valid_request_keeps_its_arguments(self):
        r = decode_request(b'{"v":1,"id":"a1","cmd":"generate","prompt":"x","seed":3}')
        assert (r.id, r.cmd, r.args) == ("a1", "generate", {"prompt": "x", "seed": 3})

    @pytest.mark.parametrize(
        "line, request_id",
        [
            (b"not json", None),
            (b"[1, 2]", None),
            (b'{"id":"a","cmd":"hello"}', "a"),  # missing version
            (b'{"v":2,"id":"a","cmd":"hello"}', "a"),
            (b'{"v":true,"id":"a","cmd":"hello"}', "a"),
            (b'{"v":1,"cmd":"hello"}', None),
            (b'{"v":1,"id":"","cmd":"hello"}', None),
            (b'{"v":1,"id":"a","cmd":5}', "a"),
            (b"\xff\xfe", None),
        ],
    )
    def test_malformed_requests_are_bad_requests_carrying_any_usable_id(self, line, request_id):
        error = rejected(decode_request, line)
        assert error.code == ErrorCode.BAD_REQUEST
        assert error.request_id == request_id

    def test_unknown_command(self):
        error = rejected(decode_request, b'{"v":1,"id":"a","cmd":"paint"}')
        assert (error.code, error.request_id) == (ErrorCode.UNKNOWN_COMMAND, "a")

    @pytest.mark.parametrize(
        "line",
        [
            b'{"v":1,"id":"\\ud800","cmd":"hello"}',  # valid JSON, but a lone surrogate can't be written as UTF-8
            b'{"v":1,"id":"a\\udfff","cmd":"unload"}',
            b'{"v":2,"id":"\\ud800","cmd":"hello"}',  # checked before the version: that error would echo the id too
        ],
    )
    def test_an_id_with_a_lone_surrogate_is_refused_without_an_id(self, line):
        error = rejected(decode_request, line)
        assert (error.code, error.request_id) == (ErrorCode.BAD_REQUEST, None)
        assert error.message == 'Request "id" is not valid Unicode.'

    def test_an_id_with_an_escaped_surrogate_pair_is_valid(self):
        r = decode_request(b'{"v":1,"id":"\\ud83d\\ude00","cmd":"hello"}')
        assert r.id == "\N{GRINNING FACE}"


class TestEncode:
    def test_event_is_one_json_line_with_envelope(self):
        line = encode_event("progress", "9", step=1, of=8)
        assert line.endswith(b"\n") and line.count(b"\n") == 1
        assert json.loads(line) == {"v": 1, "id": "9", "event": "progress", "step": 1, "of": 8}

    def test_newlines_and_unicode_in_strings_stay_on_one_line(self):
        line = encode_event("error", None, code="x", message="line one\nline two — ✓")
        assert line.count(b"\n") == 1
        assert json.loads(line)["message"] == "line one\nline two — ✓"

    def test_nan_is_refused(self):
        with pytest.raises(ValueError):
            encode_event("stats", None, mlx_active_gb=float("nan"))


class TestGenerateParams:
    def test_defaults(self, out):
        p = parse_params(request("generate", **generate_args(out)))
        assert isinstance(p, GenerateParams)
        assert (p.width, p.height, p.steps, p.guidance, p.preview_every) == (1024, 1024, None, None, 0)
        assert p.negative_prompt is None and p.init_image is None

    def test_empty_negative_prompt_means_none(self, out):
        p = parse_params(request("generate", **generate_args(out, negative_prompt="")))
        assert p.negative_prompt is None

    @pytest.mark.parametrize(
        "overrides, fragment",
        [
            ({"prompt": None}, "'prompt' is required"),
            ({"prompt": "   "}, "'prompt' must not be empty"),
            ({"seed": True}, "'seed' must be an integer"),
            ({"seed": -1}, "'seed' must be at least 0"),
            ({"seed": 2**32}, "'seed' must be at most"),
            ({"steps": "8"}, "'steps' must be an integer"),
            ({"steps": 0}, "'steps' must be at least 1"),
            ({"guidance": float("inf")}, "'guidance' must be a finite number"),
            ({"width": 1.5}, "'width' must be an integer"),
            ({"image_strength": 1.5}, "'image_strength' must be at most 1.0"),
            ({"output_path": "relative.png"}, "absolute path"),
            ({"output_path": "/tmp/out.gif"}, "must end in one of"),
            ({"init_image": "/nonexistent/init.png"}, "not an existing file"),
            ({"preview_every": -1}, "'preview_every' must be at least 0"),
        ],
    )
    def test_invalid_fields(self, out, overrides, fragment):
        error = rejected(parse_params, request("generate", **generate_args(out, **overrides)))
        assert error.code == ErrorCode.BAD_REQUEST and error.request_id == "7"
        assert fragment in error.message


class TestEditParams:
    def test_defaults(self, out, reference):
        p = parse_params(request("edit", prompt="make it blue", seed=2, references=[reference], output_path=str(out / "e.png")))
        assert isinstance(p, EditParams)
        assert (p.strength, p.output_resolution, p.use_kv_cache, p.use_step_cache, p.auto_mask) == (1.0, 1024, True, False, None)

    @pytest.mark.parametrize(
        "references, fragment",
        [
            (None, "needs at least one image"),
            ([], "needs at least one image"),
            ("a.png", "must be a list of paths"),
            (["relative.png"], "absolute paths"),
            (["/nonexistent/ref.png"], "not an existing file"),
        ],
    )
    def test_references_are_checked(self, out, references, fragment):
        args = {"prompt": "x", "seed": 1, "references": references, "output_path": str(out / "e.png")}
        assert fragment in rejected(parse_params, request("edit", **args)).message

    def test_auto_mask_is_a_description_not_a_flag(self, out, reference):
        args = {"prompt": "x", "seed": 1, "references": [reference], "output_path": str(out / "e.png"), "auto_mask": True}
        assert "'auto_mask' must be a string" in rejected(parse_params, request("edit", **args)).message


class TestLoadParams:
    def test_defaults(self):
        p = parse_params(request("load", model="z-image-turbo"))
        assert isinstance(p, LoadParams)
        assert (p.checkpoint, p.quantize, p.low_ram, p.loras) == (None, None, False, ())

    @pytest.mark.parametrize(
        "overrides, fragment",
        [
            ({"model": None}, "'model' is required"),
            ({"quantize": 7}, "'quantize' must be one of"),
            ({"compute_precision": "float64"}, "'compute_precision' must be one of"),
            ({"checkpoint": "not a repo"}, "Hugging Face repo"),
            ({"checkpoint": "a/b/c"}, "Hugging Face repo"),
            ({"loras": [{"scale": 1}]}, "list of"),
        ],
    )
    def test_invalid_fields(self, overrides, fragment):
        args = {"model": "z-image-turbo", **overrides}
        assert fragment in rejected(parse_params, request("load", **args)).message

    def test_checkpoint_accepts_repo_or_absolute_path(self):
        assert parse_params(request("load", model="m", checkpoint="org/name")).checkpoint == "org/name"
        assert parse_params(request("load", model="m", checkpoint="/models/x")).checkpoint == "/models/x"
