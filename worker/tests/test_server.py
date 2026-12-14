"""Command handling through the server with the fake engine: ordering, busy, cancel and errors."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conftest import make_model_folder
from qwartz import registry


def gen_args(out: Path, name: str = "a.png", **overrides) -> dict:
    return {"prompt": "a lighthouse at dusk", "seed": 42, "width": 256, "height": 192, "output_path": str(out / name), **overrides}


class TestHandshake:
    def test_hello_reports_protocol_engine_and_families(self, worker):
        request_id = worker.send("hello")
        ready = worker.wait_for("ready", request_id)
        assert ready["v"] == 1 and ready["protocol"] == 1 and ready["engine"] == "fake"
        assert {"z_image", "qwen21"} <= set(ready["families"])
        assert isinstance(ready["pid"], int)

    def test_models_lists_registry_with_cache_state(self, worker):
        request_id = worker.send("models")
        models = {m["key"]: m for m in worker.wait_for("models", request_id)["models"]}
        assert models["z-image-turbo"]["checkpoints"][0]["cached"] is False
        assert models["qwen-image-2.1-turbo"]["max_references"] == 10
        assert models["qwen-image-2.1-turbo"]["size_multiple"] == 32


class TestCustomModels:
    def test_ready_reports_models_dir(self, custom_worker, models_dir, worker):
        assert custom_worker.wait_for("ready", custom_worker.send("hello"))["models_dir"] == str(models_dir)
        assert worker.wait_for("ready", worker.send("hello"))["models_dir"] is None

    def test_models_lists_custom_and_unusable(self, custom_worker, models_dir):
        make_model_folder(models_dir, "my_qwen-image-2.1-turbo")
        make_model_folder(models_dir, "mystery")
        event = custom_worker.wait_for("models", custom_worker.send("models"))
        models = {m["key"]: m for m in event["models"]}
        custom = models["custom:my_qwen-image-2.1-turbo"]
        assert (custom["custom"], custom["base"], custom["max_references"]) == (True, "qwen-image-2.1-turbo", 10)
        assert custom["checkpoints"][0]["cached"] is True
        assert models["z-image-turbo"]["custom"] is False
        assert [u["name"] for u in event["unusable"]] == ["mystery"]

    def test_models_rescans_each_time(self, custom_worker, models_dir):
        assert custom_worker.wait_for("models", custom_worker.send("models"))["unusable"] == []
        make_model_folder(models_dir, "my_qwen-image-2.1-turbo")
        keys = [m["key"] for m in custom_worker.wait_for("models", custom_worker.send("models"))["models"]]
        assert "custom:my_qwen-image-2.1-turbo" in keys

    def test_load_custom_then_generate(self, custom_worker, models_dir, out):
        folder = make_model_folder(models_dir, "my_qwen-image-2.1-turbo")
        loaded = custom_worker.load("custom:my_qwen-image-2.1-turbo")
        assert (loaded["model"], loaded["checkpoint"], loaded["bits"]) == ("custom:my_qwen-image-2.1-turbo", str(folder.resolve()), 4)
        events = custom_worker.until_terminal(custom_worker.send("generate", **gen_args(out, width=256, height=192, steps=2)))
        assert events[-1]["event"] == "done"

    def test_custom_key_rejects_other_checkpoint(self, custom_worker, models_dir):
        make_model_folder(models_dir, "my_qwen-image-2.1-turbo")
        request_id = custom_worker.send("load", model="custom:my_qwen-image-2.1-turbo", checkpoint="someone/else")
        assert custom_worker.wait_for("error", request_id)["code"] == "bad_request"

    def test_unknown_custom_key(self, custom_worker):
        request_id = custom_worker.send("load", model="custom:nothing")
        error = custom_worker.wait_for("error", request_id)
        assert error["code"] == "bad_request" and "custom:nothing" in error["message"]


class TestBadInput:
    def test_garbage_line_gets_an_error_without_id_and_the_worker_keeps_going(self, worker):
        worker.send_raw(b"{this is not json")
        error = worker.next_event()
        assert (error["event"], error["id"], error["code"]) == ("error", None, "bad_request")
        assert worker.wait_for("ready", worker.send("hello"))

    @pytest.mark.parametrize(
        "line",
        [
            b'{"v":1,"id":"n","cmd":"hello","n":' + b"9" * 5000 + b"}",  # past Python's limit on integer digits
            b"[" * 100_000 + b"]" * 100_000,  # deeper than the json module can nest
        ],
    )
    def test_json_python_cannot_hold_is_a_bad_request_and_the_worker_keeps_going(self, worker, line):
        worker.send_raw(line)
        error = worker.next_event()
        assert (error["event"], error["id"], error["code"]) == ("error", None, "bad_request")
        assert worker.wait_for("ready", worker.send("hello"))

    @pytest.mark.parametrize("role_worker", ["worker", "chat_worker"])
    @pytest.mark.parametrize(
        "line",
        [
            b'{"v":1,"id":"\\ud800","cmd":"hello"}',  # an immediate command (reader thread)
            b'{"v":2,"id":"\\ud800","cmd":"hello"}',  # the bad-version error path
            b'{"v":1,"id":"\\ud800","cmd":"unload"}',  # a work command (main thread)
        ],
    )
    def test_an_id_that_is_not_valid_unicode_is_a_bad_request_and_the_worker_keeps_going(
        self, request, role_worker, line
    ):
        # The id is echoed in every reply, and a lone surrogate can't be written as UTF-8: treated as no id.
        w = request.getfixturevalue(role_worker)
        w.send_raw(line)
        error = w.next_event()
        assert (error["event"], error["id"], error["code"]) == ("error", None, "bad_request")
        assert error["message"] == 'Request "id" is not valid Unicode.'
        assert w.wait_for("ready", w.send("hello"))
        assert w.exit_code is None and not w.finished

    def test_an_integer_too_large_for_a_float_is_a_bad_request(self, worker, out):
        worker.load("z-image-turbo")
        request_id = worker.send("generate", **gen_args(out, guidance=10**400))
        error = worker.wait_for("error", request_id)
        assert error["code"] == "bad_request" and "'guidance' must be a finite number" in error["message"]
        request_id = worker.send("load", model="z-image-turbo", loras=[{"path": "/x.safetensors", "scale": -(10**400)}])
        error = worker.wait_for("error", request_id)
        assert error["code"] == "bad_request" and "not a finite number" in error["message"]
        assert worker.wait_for("ready", worker.send("hello"))

    def test_a_parser_bug_is_internal_and_never_ends_the_reader(self, worker, monkeypatch):
        def broken(*_args):
            raise KeyError("oops")

        monkeypatch.setattr("qwartz.server.parse_params", broken)
        request_id = worker.send("stats")
        error = worker.wait_for("error", request_id)
        assert error["code"] == "internal" and "KeyError" in error["message"]
        monkeypatch.undo()
        assert worker.wait_for("ready", worker.send("hello"))

    def test_unknown_command(self, worker):
        request_id = worker.send("paint")
        assert worker.wait_for("error", request_id)["code"] == "unknown_command"

    def test_job_before_load(self, worker, out):
        request_id = worker.send("generate", **gen_args(out))
        assert worker.wait_for("error", request_id)["code"] == "not_loaded"

    def test_model_rules_are_enforced(self, worker, out):
        worker.load("z-image-turbo")
        request_id = worker.send("generate", **gen_args(out, width=250))
        error = worker.wait_for("error", request_id)
        assert error["code"] == "bad_request" and "multiple of 16" in error["message"]

    def test_unknown_model(self, worker):
        request_id = worker.send("load", model="dream-lite")
        assert worker.wait_for("error", request_id)["code"] == "bad_request"


class TestDownloadAndLoad:
    def test_load_downloads_first_then_reports_loaded_and_stats(self, worker):
        request_id = worker.send("load", model="z-image-turbo")
        events = []
        while not events or events[-1]["event"] != "loaded":
            events.append(worker.next_event())
        progress = [e for e in events if e["event"] == "download_progress"]
        assert progress and progress[-1]["bytes"] == progress[-1]["total"] == 5_902_988_435
        assert all(a["bytes"] <= b["bytes"] for a, b in zip(progress, progress[1:]))
        loaded = events[-1]
        assert (loaded["id"], loaded["model"], loaded["bits"]) == (request_id, "z-image-turbo", 4)
        stats = worker.wait_for("stats")
        assert stats["id"] is None and stats["model"] == "z-image-turbo"

    def test_download_marks_the_checkpoint_cached(self, worker):
        request_id = worker.send("download", model="qwen-image-2.1-turbo")
        done = worker.wait_for("downloaded", request_id)
        assert done["checkpoint"] == "mflux-community/qwen-image-2-1-turbo-mflux-q4"
        models = {m["key"]: m for m in worker.wait_for("models", worker.send("models"))["models"]}
        assert models["qwen-image-2.1-turbo"]["checkpoints"][0]["cached"] is True

    def test_unload(self, worker, out):
        worker.load()
        assert worker.wait_for("unloaded", worker.send("unload"))
        request_id = worker.send("generate", **gen_args(out))
        assert worker.wait_for("error", request_id)["code"] == "not_loaded"


class TestGenerate:
    def test_progress_is_ordered_and_done_points_at_real_files(self, worker, out):
        worker.load()
        request_id = worker.send("generate", **gen_args(out, steps=5))
        events = worker.until_terminal(request_id)
        assert [e["step"] for e in events if e["event"] == "progress"] == [1, 2, 3, 4, 5]
        assert all(e["of"] == 5 for e in events if e["event"] == "progress")
        done = events[-1]
        assert done["event"] == "done" and done["seed"] == 42
        with Image.open(done["path"]) as image:
            assert image.size == (256, 192) and image.mode == "RGB"
        metadata = json.loads(Path(done["metadata_path"]).read_text())
        assert metadata["model"] == "z-image-turbo" and metadata["prompt"] == "a lighthouse at dusk"
        assert done["metadata_path"].endswith("a.metadata.json")

    def test_default_steps_come_from_the_model(self, worker, out):
        worker.load("z-image-turbo")
        events = worker.until_terminal(worker.send("generate", **gen_args(out)))
        assert events[0]["of"] == 9

    def test_same_seed_same_image(self, worker, out):
        worker.load()
        first = worker.until_terminal(worker.send("generate", **gen_args(out, "one.png")))[-1]
        second = worker.until_terminal(worker.send("generate", **gen_args(out, "two.png")))[-1]
        with Image.open(first["path"]) as a, Image.open(second["path"]) as b:
            assert np.array_equal(np.asarray(a), np.asarray(b))

    def test_qwen_output_is_rgba(self, worker, out):
        worker.load("qwen-image-2.1-turbo")
        done = worker.until_terminal(worker.send("generate", **gen_args(out, width=256, height=256)))[-1]
        with Image.open(done["path"]) as image:
            assert image.mode == "RGBA"

    def test_previews(self, worker, out):
        worker.load()
        events = worker.until_terminal(worker.send("generate", **gen_args(out, steps=6, preview_every=2)))
        previews = [e["preview_path"] for e in events if e["event"] == "progress" and e["preview_path"]]
        assert [Path(p).name for p in previews] == ["a_step2.png", "a_step4.png"]
        assert all(Path(p).is_file() for p in previews)

    def test_img2img(self, worker, out, reference):
        worker.load()
        args = gen_args(out, init_image=reference, image_strength=0.7)
        assert worker.until_terminal(worker.send("generate", **args))[-1]["event"] == "done"

    def test_output_folder_is_created(self, worker, out):
        worker.load()
        done = worker.until_terminal(worker.send("generate", **gen_args(out, "nested/deeper/a.png")))[-1]
        assert Path(done["path"]).is_file()


class TestEdit:
    def test_size_follows_the_last_reference(self, worker, out, reference):
        worker.load("qwen-image-2.1-turbo")
        args = {"prompt": "make it blue", "seed": 3, "references": [reference], "output_resolution": 512, "output_path": str(out / "e.png")}
        done = worker.until_terminal(worker.send("edit", **args))[-1]
        assert done["event"] == "done"
        assert (done["width"], done["height"]) == (640, 416)  # 3:2 at a 512² budget, multiples of 32

    def test_z_image_cannot_edit(self, worker, out, reference):
        worker.load("z-image-turbo")
        args = {"prompt": "x", "seed": 3, "references": [reference], "output_path": str(out / "e.png")}
        error = worker.until_terminal(worker.send("edit", **args))[-1]
        assert error["event"] == "error" and "cannot edit" in error["message"]


class TestConcurrency:
    def test_second_job_while_busy_is_rejected_and_the_first_finishes(self, slow_worker, out):
        slow_worker.load()
        first = slow_worker.send("generate", **gen_args(out, "one.png", steps=4))
        slow_worker.wait_for("progress", first)
        second = slow_worker.send("generate", **gen_args(out, "two.png"))
        busy = slow_worker.wait_for("error", second)
        assert busy["code"] == "busy" and first in busy["message"]
        assert slow_worker.until_terminal(first)[-1]["event"] == "done"

    def test_stats_and_hello_are_answered_while_busy(self, slow_worker, out):
        slow_worker.load()
        job = slow_worker.send("generate", **gen_args(out, steps=6))
        slow_worker.wait_for("progress", job)
        stats_id = slow_worker.send("stats")
        events = []
        while True:
            message = slow_worker.next_event()
            events.append(message)
            if message["id"] == stats_id:
                break
        assert not any(e["id"] == job and e["event"] == "done" for e in events), "stats waited for the job"
        assert message["mlx_active_gb"] > 0
        assert slow_worker.until_terminal(job)[-1]["event"] == "done"

    def test_a_slow_models_scan_doesnt_hold_up_stats(self, worker, monkeypatch):
        release = threading.Event()
        real_scan = registry.scan_custom

        def slow_scan(models_dir):
            release.wait(5)
            return real_scan(models_dir)

        monkeypatch.setattr(registry, "scan_custom", slow_scan)
        models_id = worker.send("models")
        stats_id = worker.send("stats")
        try:
            first = worker.next_event()
        finally:
            release.set()
        assert first["id"] == stats_id, "stats waited for the models scan"
        worker.wait_for("models", models_id)

    def test_cancel_stops_between_steps_and_keeps_the_model(self, slow_worker, out):
        slow_worker.load()
        job = slow_worker.send("generate", **gen_args(out, steps=20))
        slow_worker.wait_for("progress", job)
        slow_worker.send("cancel", target=job)
        events = slow_worker.until_terminal(job)
        cancelled = events[-1]
        assert cancelled["event"] == "cancelled" and 1 <= cancelled["at_step"] < 20
        assert not (out / "a.png").exists()
        after = slow_worker.until_terminal(slow_worker.send("generate", **gen_args(out, "after.png", steps=2)))
        assert after[-1]["event"] == "done"

    def test_cancel_during_download(self, slow_worker):
        job = slow_worker.send("download", model="qwen-image-2.1-turbo")
        slow_worker.wait_for("download_progress", job)
        slow_worker.send("cancel", target=job)
        assert slow_worker.until_terminal(job)[-1]["event"] == "cancelled"

    def test_the_worker_is_free_before_any_terminal_event_goes_out(self, worker, out):
        """The app sends its next job the moment it reads a terminal event, so it must not get busy."""
        free_at_terminal = []
        write = worker.sink.write

        def spy(data: bytes) -> int:
            message = json.loads(data)
            if message["event"] in ("downloaded", "loaded", "unloaded", "done", "cancelled", "error"):
                free_at_terminal.append((message["event"], worker.server._active_id))
            return write(data)

        worker.sink.write = spy
        worker.wait_for("downloaded", worker.send("download", model="z-image-turbo"))
        worker.load()
        worker.until_terminal(worker.send("generate", **gen_args(out)))
        worker.until_terminal(worker.send("generate", **gen_args(out, width=250)))  # rejected by the model rules
        worker.wait_for("unloaded", worker.send("unload"))
        assert [event for event, _ in free_at_terminal] == ["downloaded", "loaded", "done", "error", "unloaded"]
        assert all(active is None for _, active in free_at_terminal), free_at_terminal

    def test_back_to_back_jobs_are_accepted(self, worker, out):
        worker.load()
        for n in range(5):
            assert worker.until_terminal(worker.send("generate", **gen_args(out, f"{n}.png")))[-1]["event"] == "done"

    def test_cancel_for_another_or_finished_job_is_ignored(self, worker):
        worker.send("cancel", target="nope")
        assert worker.wait_for("ready", worker.send("hello"))


class TestShutdown:
    def test_shutdown_says_bye_and_returns_zero(self, worker):
        request_id = worker.send("shutdown")
        assert worker.wait_for("bye", request_id)
        worker.join()
        assert worker.finished and worker.exit_code == 0

    def test_shutdown_cancels_the_running_job(self, slow_worker, out):
        slow_worker.load()
        job = slow_worker.send("generate", **gen_args(out, steps=50))
        slow_worker.wait_for("progress", job)
        bye_id = slow_worker.send("shutdown")
        assert slow_worker.until_terminal(job)[-1]["event"] == "cancelled"
        assert slow_worker.wait_for("bye", bye_id)

    def test_stdin_closing_ends_the_worker(self, worker):
        worker.close()
        assert worker.finished and worker.exit_code == 0
