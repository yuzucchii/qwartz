"""The hub helper's one-shot commands: scan, search, inspect, whoami and parse (docs/PROTOCOL.md, Hub helper).

`main()` runs in-process with the recorded fixtures (`--fake fixtures/hub`), and its events are read from the
captured stdout. Nothing here touches the network or the user's token: the token file and the stored tokens are
pointed at a temporary folder, and the real backend is only driven through a mock transport.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import huggingface_hub
import pytest
from conftest import flock_held_by_another_process, make_chat_folder, make_model_folder
from huggingface_hub.utils._http import default_client_factory

from qwartz import downloads, hub
from qwartz.catalog import INSTALL_RECORD, RepoMeta
from qwartz.registry import CHAT_MODELS, MODELS

FIXTURES = Path(__file__).parent / "fixtures" / "hub"
DIGIFLOW = "digiflow/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit"
DIGIFLOW_SHA = "6471ad9cbc5f4de34601d52380bfc0fabdfffc7f"
DIGIFLOW_FOLDER = "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit"
PHI = "tbhrc/phi_3_5_mini_instruct_4bit"
PHI_SHA = "ba906a71b6d19447f5fc3c9bfcf115ba2e0f6fe6"
PHI_FOLDER = "phi_3_5_mini_instruct_4bit"
Z_IMAGE = "mflux-community/z-image-turbo-mflux-q4"
GGUF = "mradermacher/Qwen3.5-9B-USS-Emergent-i1-GGUF"
QWEN_BF16 = "mlx-community/Qwen3-0.6B-bf16"
WHISPER = "mlx-community/whisper-tiny-mlx-q4"
NO_WEIGHTS = "No model*.safetensors weights; mlx-lm 0.32.2 can't load this layout."
BIG, SMALL = "deepseek-v4-qwen3.5-9b", "phi-3.5-mini"
# This Mac: 16 GiB of RAM and mlx's recommended working set (RECON §8).
RAM16 = ("--ram-bytes", "17179869184", "--working-set-bytes", "12713115648")
TOKEN = "hf_" + "abcdefghijklmnopqrstuvwxyzABCDEFGH"  # 34 letters: the shape of a real token, not a real one


@pytest.fixture(autouse=True)
def no_real_token(tmp_path, monkeypatch):
    """No test sees the user's token: no token variables, and the token files moved into a temporary folder."""
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGING_FACE_API", "HF_OIDC_RESOURCE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(huggingface_hub.constants, "HF_TOKEN_PATH", str(tmp_path / "hf-home" / "token"))
    monkeypatch.setattr(huggingface_hub.constants, "HF_STORED_TOKENS_PATH", str(tmp_path / "hf-home" / "stored"))
    monkeypatch.setattr(downloads, "is_complete", lambda repo, revision: False)  # never the user's real cache


def run(capsys, *argv: str) -> tuple[int, list[dict], str]:
    """main(argv) in-process: (exit status, the stdout events, stderr)."""
    code = hub.main(list(argv))
    out, err = capsys.readouterr()
    return code, [json.loads(line) for line in out.splitlines()], err


def fake(*argv: str) -> tuple[str, ...]:
    return ("--fake", str(FIXTURES), *argv)


def fixture_info(repo: str) -> dict:
    return json.loads((FIXTURES / repo.replace("/", "--") / "info.json").read_text())


def folder_bytes(folder: Path) -> int:
    """The folder's files without hidden ones, as `installed` counts them."""
    total = 0
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        total += sum(os.path.getsize(os.path.join(root, f)) for f in files if not f.startswith("."))
    return total


def record(repo: str, sha: str, status: str = "complete", kind: str = "chat", files: dict | None = None) -> str:
    return json.dumps({
        "status": status, "repo": repo, "sha": sha, "kind": kind, "base": "qwen3_5", "include": [], "exclude": [],
        "files": files or {}, "pid": os.getpid(), "started": "2026-12-13T10:00:00Z",
        "finished": "2026-12-13T10:05:00Z" if status == "complete" else None,
    })  # fmt: skip


def add_commit(folder: Path, commit: str) -> None:
    """What `hf download --local-dir` writes beside config.json: the commit, the etag and the time."""
    metadata = folder / ".cache" / "huggingface" / "download" / "config.json.metadata"
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(f'{commit}\n"0123abcd"\n1765620000.0\n')


# search ---------------------------------------------------------------------------------------------------------


def test_search_emits_results_then_done(capsys):
    code, events, _ = run(capsys, *fake("search", "--query", "qwen3.5", "--limit", "5", *RAM16))
    assert code == 0
    results, done = events[:-1], events[-1]
    assert results and all(e["event"] == "result" for e in results)
    assert all(e["classification"]["kind"] in ("chat", "image", "unsupported", "check") for e in results)
    assert done == {"event": "done", "count": len(results)}
    # The query matches repo ids; the Hub's order (downloads, highest first) is kept.
    assert [e["repo"] for e in results] == [DIGIFLOW, GGUF]
    assert set(results[0]) == {
        "event", "repo", "downloads", "likes", "last_modified", "library", "pipeline_tag", "gated", "params",
        "bytes", "fit", "classification",
    }  # fmt: skip
    # --limit caps the results; only repos tagged mlx come back (the AWQ and bitsandbytes fixtures aren't).
    code, events, _ = run(capsys, *fake("search", "--query", "", "--limit", "2", *RAM16))
    assert [e["repo"] for e in events[:-1]] == [Z_IMAGE, DIGIFLOW]
    code, events, _ = run(capsys, *fake("search", "--query", "", "--sort", "updated", *RAM16))
    assert [e["last_modified"] for e in events[:-1]] == sorted((e["last_modified"] for e in events[:-1]), reverse=True)
    assert events[-1]["count"] == 6


def test_search_kind_chat_filters(capsys):
    _, events, _ = run(capsys, *fake("search", "--query", "", *RAM16))
    kinds = {e["repo"]: e["classification"]["kind"] for e in events[:-1]}
    assert kinds == {
        Z_IMAGE: "image", DIGIFLOW: "chat", GGUF: "unsupported", QWEN_BF16: "chat", WHISPER: "unsupported", PHI: "chat",
    }  # fmt: skip
    _, events, _ = run(capsys, *fake("search", "--query", "", "--kind", "chat", *RAM16))
    assert [e["repo"] for e in events[:-1]] == [DIGIFLOW, QWEN_BF16, PHI]
    assert events[-1] == {"event": "done", "count": 3}
    _, events, _ = run(capsys, *fake("search", "--query", "", "--kind", "image", *RAM16))
    assert [e["repo"] for e in events[:-1]] == [Z_IMAGE]


def test_search_estimates_bytes_per_dtype(capsys):
    _, events, _ = run(capsys, *fake("search", "--query", "", *RAM16))
    results = {e["repo"]: e for e in events[:-1]}
    big = results[DIGIFLOW]
    # U32 8,952,741,888 × (4/8 + 4/64) + BF16 457,071,856 × 2: bits from the trimmed config ({"bits": 4}).
    assert big["bytes"] == 5950061024
    assert (big["fit"], big["gated"], big["params"]) == ("fits", None, 9409813744)
    assert (big["library"], big["pipeline_tag"], big["downloads"], big["likes"]) == ("mlx", "text-generation", 6850, 14)
    assert big["last_modified"] == "2026-11-08T06:51:58.000Z"
    assert big["classification"] == {
        "kind": "chat", "reason": None, "notes": ["Vision part unused"], "base": "qwen3_5", "bits": 4,
        "builtin": BIG,
    }  # fmt: skip
    # Phi's trimmed config has no quantization: the bits come from "…_4bit" in its name.
    assert results[PHI]["bytes"] == 3820879872 * 9 // 16 + 199680 * 2
    assert results[QWEN_BF16]["bytes"] == 596049920 * 2
    # An mflux repo has no per-dtype counts; its fit comes from its base's peak_gb (Z-Image: 6.6 GB).
    assert (results[Z_IMAGE]["bytes"], results[Z_IMAGE]["fit"]) == (None, "fits")
    assert (results[GGUF]["bytes"], results[GGUF]["fit"]) == (None, None)
    assert results[WHISPER]["fit"] is None


def test_estimate_bytes_rules():
    def meta(repo: str = "a/b", **fields) -> RepoMeta:
        return RepoMeta(repo=repo, **fields)

    assert hub.estimate_bytes(meta(dtypes={"U32": 512})) is None  # U32 with the bits unknown
    assert hub.estimate_bytes(meta("a/b-8bit", dtypes={"U32": 512})) == 512 * (8 * 64 + 32) // (8 * 64)
    quantized = {"quantization": {"bits": 3, "group_size": 32}}
    assert hub.estimate_bytes(meta(config=quantized, dtypes={"U32": 512, "F32": 10})) == 512 * 128 // 256 + 40
    assert hub.estimate_bytes(meta(config={"text_config": {"quantization_config": {"bits": 2}}}, dtypes={"U32": 64}))
    assert hub.estimate_bytes(meta(dtypes={"I32": 10, "F16": 10})) is None  # AWQ, GPTQ: any other dtype
    assert hub.estimate_bytes(meta(dtypes=None)) is None
    assert hub.estimate_bytes(meta(dtypes={"BF16": 7, "F16": 3})) == 20


def test_search_arguments_are_checked(capsys):
    for limit in ("0", "101"):
        code, events, _ = run(capsys, *fake("search", "--query", "x", "--limit", limit))
        assert code == 1
        assert events == [{"event": "error", "code": "bad_request", "message": "--limit must be between 1 and 100."}]
    code, events, _ = run(capsys, *fake("search", "--query", "x", "--ram-bytes", "0"))
    assert (code, events[0]["code"]) == (1, "bad_request")
    with pytest.raises(SystemExit):  # not an event: argparse's usage error
        hub.build_parser().parse_args(["search", "--query", "x", "--kind", "video"])
    assert hub.main(["search", "--query", "x", "--kind", "video"]) == 2
    assert capsys.readouterr().out == ""


# inspect --------------------------------------------------------------------------------------------------------


def test_inspect_default_chat_model(capsys, models_dir):
    code, events, _ = run(capsys, *fake("inspect", "--repo", DIGIFLOW, "--models-dir", str(models_dir), *RAM16))
    assert code == 0 and len(events) == 1
    inspection = events[0]
    assert inspection["event"] == "inspection"
    assert set(inspection) == {
        "event", "repo", "sha", "classification", "files", "total_bytes", "folder_name", "fit", "license", "gated",
        "command",
    }  # fmt: skip
    assert (inspection["repo"], inspection["sha"]) == (DIGIFLOW, DIGIFLOW_SHA)
    siblings = fixture_info(DIGIFLOW)["siblings"]
    expected = sorted((s["rfilename"], s["size"]) for s in siblings if not s["rfilename"].endswith(".py"))
    assert [(f["path"], f["size"]) for f in inspection["files"]] == expected
    assert inspection["total_bytes"] == sum(size for _, size in expected) == 5975599072
    assert inspection["folder_name"] == DIGIFLOW_FOLDER
    assert inspection["fit"] == "fits"
    assert (inspection["license"], inspection["gated"]) == ("apache-2.0", None)
    assert inspection["classification"] == {
        "kind": "chat", "reason": None, "notes": ["Vision part unused"], "base": "qwen3_5", "bits": 4,
        "builtin": BIG,
    }  # fmt: skip
    assert inspection["command"] == (
        f"hf download {DIGIFLOW} --revision {DIGIFLOW_SHA} --exclude '*.py'"
        f" --local-dir '{models_dir}/{DIGIFLOW_FOLDER}'"
    )
    # Phi ships three .py files mlx-lm never runs: they are left out of the plan and the size.
    _, events, _ = run(capsys, *fake("inspect", "--repo", PHI, "--models-dir", str(models_dir), *RAM16))
    phi = events[0]
    assert not any(f["path"].endswith(".py") for f in phi["files"])
    assert phi["total_bytes"] == CHAT_MODELS[SMALL].size_bytes == 2152083759
    assert phi["classification"]["builtin"] == SMALL and phi["classification"]["bits"] == 4
    assert (phi["license"], phi["fit"]) == ("mit", "fits")
    # A built-in image repo: classified with its base, its fit from the base's peak.
    _, events, _ = run(capsys, *fake("inspect", "--repo", Z_IMAGE, "--models-dir", str(models_dir), *RAM16))
    z = events[0]
    assert (z["classification"]["kind"], z["classification"]["builtin"], z["fit"]) == ("image", "z-image-turbo", "fits")
    assert z["total_bytes"] == MODELS["z-image-turbo"].checkpoints[0].size_bytes
    # The revision defaults to main, which resolves to the commit; the full commit works too.
    argv = ("inspect", "--repo", DIGIFLOW, "--revision", DIGIFLOW_SHA, "--models-dir", str(models_dir), *RAM16)
    _, events, _ = run(capsys, *fake(*argv))
    assert events[0]["sha"] == DIGIFLOW_SHA


def test_inspect_honours_include_exclude(capsys, models_dir):
    argv = ("inspect", "--repo", DIGIFLOW, "--models-dir", str(models_dir), *RAM16)
    _, events, _ = run(capsys, *fake(*argv, "--include", "*.json", "--include", "model-*", "--exclude", "tokenizer*"))
    inspection = events[0]
    paths = [f["path"] for f in inspection["files"]]
    siblings = {s["rfilename"]: s["size"] for s in fixture_info(DIGIFLOW)["siblings"]}
    expected = sorted(
        p for p in siblings if (p.endswith(".json") or p.startswith("model-")) and not p.startswith("tokenizer")
    )
    assert paths == expected
    assert "tokenizer_config.json" not in paths and "model-00002-of-00002.safetensors" in paths
    assert inspection["total_bytes"] == sum(siblings[p] for p in expected)
    assert inspection["command"] == (
        f"hf download {DIGIFLOW} --revision {DIGIFLOW_SHA} --include '*.json' --include 'model-*'"
        f" --exclude 'tokenizer*' --exclude '*.py' --local-dir '{models_dir}/{DIGIFLOW_FOLDER}'"
    )
    assert inspection["classification"]["kind"] == "chat"
    # The classification is of what install would fetch: without the weights, nothing can load.
    _, events, _ = run(capsys, *fake(*argv, "--exclude", "*.safetensors"))
    inspection = events[0]
    assert not any(f["path"].endswith(".safetensors") for f in inspection["files"])
    assert inspection["classification"]["kind"] == "unsupported"
    assert inspection["classification"]["reason"] == NO_WEIGHTS
    assert inspection["fit"] is None
    assert inspection["command"].count("--exclude '*.py'") == 1
    # *.py given by the user isn't repeated.
    _, events, _ = run(capsys, *fake(*argv, "--exclude", "*.py"))
    assert events[0]["command"].count("'*.py'") == 1


def test_inspect_unknown_repo_is_not_found_exit_1(capsys):
    code, events, _ = run(capsys, *fake("inspect", "--repo", "nobody/nothing-here"))
    assert code == 1
    assert len(events) == 1 and events[0]["event"] == "error" and events[0]["code"] == "not_found"
    assert "nobody/nothing-here" in events[0]["message"]
    code, events, _ = run(capsys, *fake("inspect", "--repo", DIGIFLOW, "--revision", "no-such-branch"))
    assert (code, events[-1]["code"]) == (1, "not_found")
    assert "no-such-branch" in events[-1]["message"]
    for bad in ("not a repo", "a/b/c", "../x", "a--b/c"):
        code, events, _ = run(capsys, *fake("inspect", "--repo", bad))
        assert (code, events[-1]["code"]) == (1, "bad_request")


def test_folder_name_for_collisions(models_dir):
    assert hub.folder_name_for(DIGIFLOW, models_dir, DIGIFLOW_SHA) == DIGIFLOW_FOLDER
    taken = make_chat_folder(models_dir, DIGIFLOW_FOLDER, files={INSTALL_RECORD: record("someone/else", "1" * 40)})
    assert hub.folder_name_for(DIGIFLOW, models_dir, DIGIFLOW_SHA) == f"{DIGIFLOW_FOLDER}--digiflow"
    (taken / INSTALL_RECORD).write_text(record(DIGIFLOW.upper(), DIGIFLOW_SHA))  # the same repo, however spelled
    assert hub.folder_name_for(DIGIFLOW, models_dir, DIGIFLOW_SHA) == DIGIFLOW_FOLDER
    # Without a record, the commit hf download recorded decides.
    (taken / INSTALL_RECORD).unlink()
    add_commit(taken, "2" * 40)
    assert hub.folder_name_for(DIGIFLOW, models_dir, DIGIFLOW_SHA) == f"{DIGIFLOW_FOLDER}--digiflow"
    add_commit(taken, DIGIFLOW_SHA)
    assert hub.folder_name_for(DIGIFLOW, models_dir, DIGIFLOW_SHA) == DIGIFLOW_FOLDER


def test_folder_name_for_a_paused_install(models_dir):
    # A paused .installing-<name> takes the name too, unless its record names this repo (a resume).
    staging = models_dir / f"{hub.STAGING_PREFIX}{DIGIFLOW_FOLDER}"
    staging.mkdir()
    (staging / INSTALL_RECORD).write_text(record("someone/else", "1" * 40, status="installing"))
    assert hub.folder_name_for(DIGIFLOW, models_dir, DIGIFLOW_SHA) == f"{DIGIFLOW_FOLDER}--digiflow"
    assert hub.folder_name_for(DIGIFLOW, models_dir, DIGIFLOW_SHA, "mine") == "mine"  # another name is free
    (staging / INSTALL_RECORD).write_text(record(DIGIFLOW.upper(), DIGIFLOW_SHA, status="installing"))
    assert hub.folder_name_for(DIGIFLOW, models_dir, DIGIFLOW_SHA) == DIGIFLOW_FOLDER
    # The same repo at another commit keeps the name: install then refuses it (PROTOCOL, install, Order 3).
    (staging / INSTALL_RECORD).write_text(record(DIGIFLOW, "2" * 40, status="installing"))
    assert hub.folder_name_for(DIGIFLOW, models_dir, DIGIFLOW_SHA) == DIGIFLOW_FOLDER
    # No record, or one Qwartz can't read: it can't be this repo's.
    (staging / INSTALL_RECORD).write_text("[]")
    assert hub.folder_name_for(DIGIFLOW, models_dir, DIGIFLOW_SHA) == f"{DIGIFLOW_FOLDER}--digiflow"
    (staging / INSTALL_RECORD).unlink()
    assert hub.folder_name_for(DIGIFLOW, models_dir, DIGIFLOW_SHA) == f"{DIGIFLOW_FOLDER}--digiflow"
    # Something else under that name, such as a file or a link, isn't a paused install this repo can resume.
    staging.rmdir()
    elsewhere = models_dir.parent / "elsewhere"
    target = make_chat_folder(elsewhere, "target", files={INSTALL_RECORD: record(DIGIFLOW, DIGIFLOW_SHA)})
    staging.symlink_to(target)
    assert hub.folder_name_for(DIGIFLOW, models_dir, DIGIFLOW_SHA) == f"{DIGIFLOW_FOLDER}--digiflow"
    staging.unlink()
    staging.write_text("")
    assert hub.folder_name_for(DIGIFLOW, models_dir, DIGIFLOW_SHA) == f"{DIGIFLOW_FOLDER}--digiflow"


def test_inspect_names_the_folder_by_author_when_taken(capsys, models_dir):
    make_chat_folder(models_dir, DIGIFLOW_FOLDER, files={INSTALL_RECORD: record("someone/else", "1" * 40)})
    _, events, _ = run(capsys, *fake("inspect", "--repo", DIGIFLOW, "--models-dir", str(models_dir), *RAM16))
    assert events[0]["folder_name"] == f"{DIGIFLOW_FOLDER}--digiflow"
    assert events[0]["command"].endswith(f"--local-dir '{models_dir}/{DIGIFLOW_FOLDER}--digiflow'")


def test_inspect_names_the_folder_by_author_when_another_repo_is_paused_there(capsys, models_dir):
    staging = models_dir / f"{hub.STAGING_PREFIX}{DIGIFLOW_FOLDER}"
    staging.mkdir()
    (staging / INSTALL_RECORD).write_text(record("someone/else", "1" * 40, status="installing"))
    _, events, _ = run(capsys, *fake("inspect", "--repo", DIGIFLOW, "--models-dir", str(models_dir), *RAM16))
    assert events[0]["folder_name"] == f"{DIGIFLOW_FOLDER}--digiflow"
    assert events[0]["command"].endswith(f"--local-dir '{models_dir}/{DIGIFLOW_FOLDER}--digiflow'")


def test_hf_command_line_and_its_quoting(tmp_path):
    folder = tmp_path / "it's here"
    argv = hub.hf_command_line("a/b", "c" * 40, ["*.json", "sub/"], ["x y"], folder)
    assert argv == [
        "download", "a/b", "--revision", "c" * 40, "--include", "*.json", "--include", "sub/", "--exclude", "x y",
        "--exclude", "*.py", "--local-dir", str(folder),
    ]  # fmt: skip
    quoted_folder = str(folder).replace("'", "'\"'\"'")
    assert hub.command_text(argv) == (
        f"hf download a/b --revision {'c' * 40} --include '*.json' --include 'sub/' --exclude 'x y'"
        f" --exclude '*.py' --local-dir '{quoted_folder}'"
    )


# scan -----------------------------------------------------------------------------------------------------------


def test_scan_lists_installed_paused_and_builtins(capsys, monkeypatch, tmp_path, models_dir):
    monkeypatch.setattr(downloads, "is_complete", lambda repo, revision: repo == Z_IMAGE)
    big = make_chat_folder(
        models_dir, DIGIFLOW_FOLDER, model_type="qwen3_5", files={INSTALL_RECORD: record(DIGIFLOW, DIGIFLOW_SHA)}
    )
    heretic = make_model_folder(tmp_path / "elsewhere", "Qwen-Image-2.1-Heretic-mlx-4bit")
    (models_dir / heretic.name).symlink_to(heretic, target_is_directory=True)
    half = make_chat_folder(models_dir, "half-chat", missing=(2,))
    (models_dir / "notes.txt").write_text("not a model")
    (models_dir / "notes-link").symlink_to(models_dir / "notes.txt")  # a link to a file: skipped like the file
    (models_dir / "gone").symlink_to(tmp_path / "deleted-model", target_is_directory=True)
    (models_dir / ".Trash").mkdir()
    # A paused install whose record names a live process (this one) while nobody holds its lock.
    phi = models_dir / f".installing-{PHI_FOLDER}"
    phi.mkdir()
    planned = {"config.json": 10, "model.safetensors": 1000}
    (phi / INSTALL_RECORD).write_text(record(PHI, PHI_SHA, status="installing", files=planned))
    (phi / "config.json").write_bytes(b"{" + b" " * 8 + b"}")
    partial = phi / ".cache" / "huggingface" / "download" / "model.safetensors.abc.incomplete"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"x" * 400)
    (phi / hub.INSTALL_LOCK).write_text(f"{os.getpid()}\n")
    # A paused install whose lock another process holds, and one without a record.
    other = models_dir / ".installing-other"
    other.mkdir()
    (other / INSTALL_RECORD).write_text(record("someone/other", "3" * 40, status="installing", files={"a.json": 5}))
    (other / hub.INSTALL_LOCK).write_text("")
    (models_dir / ".installing-broken").mkdir()

    with flock_held_by_another_process(other / hub.INSTALL_LOCK, "LOCK_EX"):
        code, events, _ = run(capsys, "scan", "--models-dir", str(models_dir))
    assert code == 0 and len(events) == 1
    scan = events[0]
    assert set(scan) == {"event", "installed", "paused", "builtin_image", "chat_models", "chat_unusable"}
    assert scan["event"] == "scan"

    installed = {e["name"]: e for e in scan["installed"]}
    assert list(installed) == [DIGIFLOW_FOLDER, "gone", "half-chat", heretic.name]
    assert installed[DIGIFLOW_FOLDER] == {
        "name": DIGIFLOW_FOLDER, "path": str(big), "kind": "chat", "usable": True, "problem": None,
        "size_bytes": folder_bytes(big), "symlink": False, "installed_by_qwartz": True, "repo": DIGIFLOW,
        "sha": DIGIFLOW_SHA, "builtin": BIG, "label": "DeepSeek-V4 Qwen3.5 9B",
    }  # fmt: skip
    assert installed[heretic.name] == {
        "name": heretic.name, "path": str(models_dir / heretic.name), "kind": "image", "usable": True,
        "problem": None, "size_bytes": folder_bytes(heretic), "symlink": True, "installed_by_qwartz": False,
        "repo": None, "sha": None, "builtin": None, "label": heretic.name,
    }  # fmt: skip
    problem = "Incomplete: 1 file missing (interrupted download?)"
    assert (installed["half-chat"]["kind"], installed["half-chat"]["usable"]) == ("chat", False)
    assert installed["half-chat"]["problem"] == problem
    gone = installed["gone"]
    assert (gone["kind"], gone["usable"], gone["symlink"], gone["size_bytes"]) == ("unknown", False, True, 0)
    assert gone["problem"] == f"The link points to a missing folder: {tmp_path / 'deleted-model'}"
    assert scan["chat_unusable"] == [{"name": "half-chat", "path": str(half), "problem": problem}]

    assert scan["paused"] == [
        {"name": "broken", "path": str(models_dir / ".installing-broken"), "repo": None, "sha": None,
         "done_bytes": 0, "total_bytes": 0, "pid_alive": False},
        {"name": "other", "path": str(other), "repo": "someone/other", "sha": "3" * 40, "done_bytes": 0,
         "total_bytes": 5, "pid_alive": True},
        {"name": PHI_FOLDER, "path": str(phi), "repo": PHI, "sha": PHI_SHA, "done_bytes": 10, "total_bytes": 1010,
         "pid_alive": False},
    ]  # fmt: skip

    assert scan["builtin_image"] == [
        {"key": key, "label": spec.label, "repo": spec.checkpoints[0].repo, "bytes": spec.checkpoints[0].size_bytes,
         "cached": key == "z-image-turbo"}
        for key, spec in MODELS.items()
    ]  # fmt: skip

    chat = scan["chat_models"]
    assert [c["key"] for c in chat] == [BIG, SMALL]
    assert all(set(c) == set(CHAT_MODELS[BIG].to_json()) | {"installed"} for c in chat)
    assert (chat[0]["installed"], chat[0]["path"]) == (True, str(big))
    assert (chat[1]["installed"], chat[1]["path"]) == (False, None)
    assert chat[1] == {**CHAT_MODELS[SMALL].to_json(), "installed": False}


def test_scan_builtin_by_name_and_commit_and_a_second_copy(capsys, models_dir):
    by_name = make_chat_folder(models_dir, PHI_FOLDER, model_type="phi3")
    add_commit(by_name, PHI_SHA)
    by_record = make_chat_folder(
        models_dir, "phi-copy", model_type="phi3", files={INSTALL_RECORD: record(PHI, PHI_SHA)}
    )
    (by_record / "qwartz.toml").write_text('label = "My Phi"\n')
    custom = make_chat_folder(models_dir, "my-llama", files={"qwartz.toml": 'label = "Llama, mine"\n'})
    _, events, _ = run(capsys, "scan", "--models-dir", str(models_dir))
    scan = events[0]
    installed = {e["name"]: e for e in scan["installed"]}
    # Both copies are the built-in. The one a record names is the one chat uses; the other isn't listed again.
    assert {k: installed[PHI_FOLDER][k] for k in ("builtin", "repo", "sha", "installed_by_qwartz", "label")} == {
        "builtin": SMALL, "repo": PHI, "sha": PHI_SHA, "installed_by_qwartz": False, "label": "Phi-3.5 mini",
    }  # fmt: skip
    assert (installed["phi-copy"]["builtin"], installed["phi-copy"]["installed_by_qwartz"]) == (SMALL, True)
    assert installed["phi-copy"]["label"] == "Phi-3.5 mini"
    assert (installed["my-llama"]["builtin"], installed["my-llama"]["label"]) == (None, "Llama, mine")
    chat = scan["chat_models"]
    assert [c["key"] for c in chat] == [BIG, SMALL, "custom:my-llama"]
    assert (chat[1]["installed"], chat[1]["path"]) == (True, str(by_record))
    assert (chat[2]["installed"], chat[2]["path"], chat[2]["label"]) == (True, str(custom), "Llama, mine")


def test_scan_of_a_missing_folder(capsys, tmp_path):
    code, events, _ = run(capsys, "scan", "--models-dir", str(tmp_path / "nowhere"))
    assert code == 0
    scan = events[0]
    assert (scan["installed"], scan["paused"], scan["chat_unusable"]) == ([], [], [])
    assert [(c["key"], c["installed"]) for c in scan["chat_models"]] == [(BIG, False), (SMALL, False)]
    assert [b["key"] for b in scan["builtin_image"]] == list(MODELS)


# whoami ---------------------------------------------------------------------------------------------------------


def test_whoami_none_without_token_file(capsys):
    code, events, _ = run(capsys, *fake("whoami"))
    assert (code, events) == (0, [{"event": "whoami", "user": None, "source": "none"}])


def test_whoami_source_settings_when_HF_TOKEN_set(capsys, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    code, events, _ = run(capsys, *fake("whoami"))
    assert (code, events) == (0, [{"event": "whoami", "user": "fixture-user", "source": "settings"}])


def test_whoami_source_login_with_token_file(capsys):
    token_file = Path(huggingface_hub.constants.HF_TOKEN_PATH)
    token_file.parent.mkdir(parents=True)
    token_file.write_text(TOKEN)
    code, events, _ = run(capsys, *fake("whoami"))
    assert (code, events) == (0, [{"event": "whoami", "user": "fixture-user", "source": "login"}])


# parse ----------------------------------------------------------------------------------------------------------

PARSED = [
    ("digiflow/X", ("digiflow/X", None, [], [], [])),
    ("  https://huggingface.co/digiflow/X/tree/main\n", ("digiflow/X", None, [], [], [])),
    ("hf.co/digiflow/X", ("digiflow/X", None, [], [], [])),
    ("https://huggingface.co/digiflow/X/resolve/main/config.json?download=true", ("digiflow/X", None, [], [], [])),
    (
        "hf download a/b --revision abc --include '*.json' --exclude '*.md' --local-dir ~/x --quiet",
        ("a/b", "abc", ["*.json"], ["*.md"], ["--local-dir ~/x", "--quiet"]),
    ),
    (
        "hf download a/b --revision=abc --include=*.json --include '*.txt' --exclude=*.md --exclude 'x y'",
        ("a/b", "abc", ["*.json", "*.txt"], ["*.md", "x y"], []),
    ),
    ("hf download a/b config.json 'model*.safetensors'", ("a/b", None, ["config.json", "model*.safetensors"], [], [])),
    ("huggingface-cli download a/b", ("a/b", None, [], [], [])),
    ("~/.local/bin/hf download a/b --repo-type model", ("a/b", None, [], [], [])),
    ("hf download a/b --type model --type=models", ("a/b", None, [], [], [])),  # hf's alias of --repo-type
    (
        "hf download a/b \\\n  --max-workers 4 -q --format json",
        ("a/b", None, [], [], ["--max-workers 4", "-q", "--format json"]),
    ),
    (
        f"HF_TOKEN={TOKEN} hf download a/b --token={TOKEN}",
        ("a/b", None, [], [], ["HF_TOKEN=***", "--token=***"]),
    ),
    (
        f"HUGGING_FACE_HUB_TOKEN=x HF_HUB_ENABLE_HF_TRANSFER=1 hf download a/b --token {TOKEN} {TOKEN}",
        ("a/b", None, [], [], ["HUGGING_FACE_HUB_TOKEN=***", "HF_HUB_ENABLE_HF_TRANSFER=1", "--token ***", "***"]),
    ),
]  # fmt: skip


@pytest.mark.parametrize(("text", "expected"), PARSED)
def test_parse_pasted_variants(text, expected):
    pasted = hub.parse_pasted(text)
    repo, revision, include, exclude, ignored = expected
    assert pasted.to_json() == {
        "repo": repo, "revision": revision, "include": include, "exclude": exclude, "ignored": ignored,
    }  # fmt: skip


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("hf download --repo-type dataset a/b", "Qwartz installs models; this is a dataset."),
        ("hf download a/b --repo-type=datasets", "Qwartz installs models; this is a dataset."),
        ("https://huggingface.co/datasets/a/b", "Qwartz installs models; this is a dataset."),
        ("https://huggingface.co/spaces/a/b", "Qwartz installs models; this is a Space."),
        ("hf download a/b --repo-type space", "Qwartz installs models; this is a Space."),
        ("hf download HuggingFaceM4/FineVision --type dataset", "Qwartz installs models; this is a dataset."),
        ("hf download a/b --type=space", "Qwartz installs models; this is a Space."),
        ("hf download a/b --type kernel", "--type must be model: Qwartz installs models."),
        ("hf download a/b --type", "--type needs a value."),
        # hf takes these as values; passed on to inspect as `--revision -x`, argparse would read an option.
        ("hf download a/b --revision=-x", "The --revision value can't start with a dash."),
        ("hf download a/b --include --quiet", "The --include value can't start with a dash."),
        ("hf download a/b --exclude=-v", "The --exclude value can't start with a dash."),
        ("hf download a/b -- -x.json", "A file name can't start with a dash."),
        ("hello world", hub.PASTE_HELP),
        ("", hub.PASTE_HELP),
        ("pip install mlx-lm", hub.PASTE_HELP),
        ("https://huggingface.co/settings/tokens", hub.PASTE_HELP),
        ("https://example.com/a/b", hub.PASTE_HELP),
        ("not/a/repo", hub.PASTE_HELP),
        ("hf download 'unbalanced", hub.PASTE_HELP),
        (TOKEN, hub.PASTE_HELP),
        ("hf download --revision abc", "The hf download line doesn't name a repo."),
        ("hf download a/b --revision", "--revision needs a value."),
    ],
)
def test_parse_rejects_with_bad_request(text, message):
    with pytest.raises(hub.HubError) as caught:
        hub.parse_pasted(text)
    assert (caught.value.code, caught.value.message) == ("bad_request", message)
    assert TOKEN not in caught.value.message


def test_parse_reads_stdin(capsys, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("hf download a/b --revision abc --include '*.json'\n"))
    code, events, _ = run(capsys, "parse")
    assert (code, events) == (
        0,
        [{"event": "parsed", "repo": "a/b", "revision": "abc", "include": ["*.json"], "exclude": [], "ignored": []}],
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO("https://huggingface.co/spaces/a/b"))
    code, events, _ = run(capsys, "parse")
    assert (code, events[-1]["code"]) == (1, "bad_request")
    # The text never comes through argv, where `ps` would show a pasted token.
    assert hub.main(["parse", "--text", "a/b"]) == 2
    assert capsys.readouterr().out == ""


# tokens ---------------------------------------------------------------------------------------------------------


def test_no_token_in_any_output(capsys, caplog, monkeypatch, models_dir, hub_transport):
    secret = "hf_test_secret"
    monkeypatch.setenv("HF_TOKEN", secret)
    make_chat_folder(models_dir, "my-llama")
    sha = "c" * 40
    sent: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """The real backend, with every failure echoing the Authorization header the Hub was sent."""
        sent.append(request.headers.get("authorization"))
        echo = f"Invalid credentials: {request.headers.get('authorization')}"
        failure = {"headers": {"X-Error-Message": echo}, "json": {"error": echo}}
        path = request.url.path
        if path == "/api/whoami-v2":
            return httpx.Response(500, **failure)
        if path == "/api/models":
            return httpx.Response(400, **failure)
        if path == "/api/models/a/b":
            return httpx.Response(200, json={"id": "a/b", "sha": sha})
        if path == f"/api/models/a/b/tree/{sha}":
            return httpx.Response(200, json=[{"type": "file", "path": "config.json", "size": 10}])
        if path == f"/a/b/resolve/{sha}/config.json":
            return httpx.Response(401, headers={"X-Error-Code": "GatedRepo", "X-Error-Message": echo})
        return httpx.Response(403, **failure)

    hub_transport(handler)
    runs = [
        ("whoami",),
        ("search", "--query", "qwen"),
        ("inspect", "--repo", "a/b", "--models-dir", str(models_dir)),
        ("inspect", "--repo", "nobody/nothing-here", "--models-dir", str(models_dir)),
        ("scan", "--models-dir", str(models_dir)),
    ]
    for argv in runs:
        assert hub.main(list(argv)) in (0, 1)
        out, err = capsys.readouterr()
        assert out and secret not in out and secret not in err
    assert sent and set(sent) == {f"Bearer {secret}"}  # the token went to the Hub, and nowhere else
    pasted = f"HF_TOKEN={secret} hf download a/b --token {secret} --token={secret}"
    monkeypatch.setattr(sys, "stdin", io.StringIO(pasted))
    assert hub.main(["parse"]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["ignored"] == ["HF_TOKEN=***", "--token ***", "--token=***"]
    assert secret not in out and secret not in err
    assert secret not in caplog.text


# The real backend, driven through a mock transport ------------------------------------------------------------


@pytest.fixture
def hub_transport():
    """Route huggingface_hub's shared HTTP client through a handler; the default client comes back after."""

    def install(handler):
        huggingface_hub.set_client_factory(lambda: httpx.Client(transport=httpx.MockTransport(handler)))

    yield install
    huggingface_hub.set_client_factory(default_client_factory)


def test_http_backend_requests(hub_transport):
    sha = "c" * 40
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path
        if path == "/api/models":
            return httpx.Response(200, json=[{"id": "a/b", "tags": ["mlx"]}, {"id": "c/d"}])
        if path == "/api/models/a/b/revision/main":
            return httpx.Response(200, json={"id": "a/b", "sha": sha})
        if path == f"/api/models/a/b/tree/{sha}" and "cursor" not in request.url.params:
            link = f'<https://huggingface.co/api/models/a/b/tree/{sha}?recursive=true&cursor=2>; rel="next"'
            files = [{"type": "file", "path": "config.json", "size": 10}, {"type": "directory", "path": "sub"}]
            return httpx.Response(200, json=files, headers={"Link": link})
        if path == f"/api/models/a/b/tree/{sha}":
            return httpx.Response(200, json=[{"type": "file", "path": "sub/model.safetensors", "size": 100}])
        if path == f"/a/b/resolve/{sha}/config.json":
            return httpx.Response(200, json={"model_type": "llama"})
        if path == f"/a/b/resolve/{sha}/big.json":
            return httpx.Response(200, content=b"{" + b" " * (hub.SMALL_FILE_LIMIT + 1) + b"}")
        if path == f"/a/b/resolve/{sha}/missing.json":
            return httpx.Response(404, headers={"X-Error-Code": "EntryNotFound"})
        if path == "/api/whoami-v2":
            return httpx.Response(200, json={"type": "user", "name": "fixture-user", "email": "nobody@example.invalid"})
        return httpx.Response(500)

    hub_transport(handler)
    backend = hub.HttpBackend()
    assert [d["id"] for d in backend.list_models("qwen", "updated", 1)] == ["a/b"]
    params = seen[-1].url.params
    assert (params["search"], params["filter"], params["sort"], params["limit"]) == ("qwen", "mlx", "lastModified", "1")
    assert params.get_list("expand") == [
        "downloads", "likes", "lastModified", "library_name", "pipeline_tag", "tags", "gated", "safetensors", "config",
    ]  # fmt: skip
    backend.list_models("", "trending", 5)
    assert "search" not in seen[-1].url.params and seen[-1].url.params["sort"] == "trendingScore"
    assert backend.model_info("a/b", "main")["sha"] == sha
    assert [(f.path, f.size) for f in backend.tree("a/b", sha)] == [("config.json", 10), ("sub/model.safetensors", 100)]
    assert backend.small_file("a/b", sha, "config.json") == {"model_type": "llama"}
    assert backend.small_file("a/b", sha, "big.json") is None  # over the limit: never read whole
    assert backend.small_file("a/b", sha, "missing.json") is None
    assert backend.whoami() == {"type": "user", "name": "fixture-user", "email": "nobody@example.invalid"}


@pytest.mark.parametrize(
    ("response", "code"),
    [
        (httpx.Response(404, headers={"X-Error-Code": "RepoNotFound"}), "not_found"),
        (httpx.Response(401, headers={"X-Error-Code": "RepoNotFound"}), "not_found"),  # private looks the same
        (httpx.Response(404, headers={"X-Error-Code": "RevisionNotFound"}), "not_found"),
        (httpx.Response(404), "not_found"),
        (httpx.Response(401), "not_found"),  # huggingface_hub reads a bare 401 on a repo as RepoNotFound
        (httpx.Response(403, headers={"X-Error-Code": "GatedRepo"}), "gated"),
        (httpx.Response(401, headers={"X-Error-Message": "Invalid credentials in Authorization header"}), "gated"),
        (httpx.Response(403), "gated"),
        (httpx.Response(503), "network"),
        (httpx.Response(429), "network"),
        (None, "network"),  # no connection
    ],
)
def test_http_backend_error_codes(hub_transport, response, code):
    def handler(request: httpx.Request) -> httpx.Response:
        if response is None:
            raise httpx.ConnectError("no route to host", request=request)
        return response

    hub_transport(handler)
    with pytest.raises(hub.HubError) as caught:
        hub.HttpBackend().model_info("a/b", "main")
    assert caught.value.code == code


def test_http_backend_whoami_with_a_rejected_token(hub_transport, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    hub_transport(lambda request: httpx.Response(401))
    assert hub.HttpBackend().whoami() is None


@pytest.mark.parametrize("status", [401, 403])
def test_http_backend_rejected_token_on_a_request_without_a_repo(hub_transport, status):
    """A search (or whoami) names no repo, so the message speaks of the token, not of a repo."""
    rejected = {"X-Error-Message": "Invalid credentials in Authorization header"}
    hub_transport(lambda request: httpx.Response(status, headers=rejected))
    calls = [lambda backend: backend.list_models("qwen", "downloads", 5)]
    if status == 403:  # a 401 from whoami means no account (above)
        calls.append(lambda backend: backend.whoami())
    for call in calls:
        with pytest.raises(hub.HubError) as caught:
            call(hub.HttpBackend())
        assert (caught.value.code, caught.value.message) == (
            "gated",
            f"Hugging Face rejected the token (HTTP {status}). Check the token in Settings, "
            "or sign in again with hf auth login.",
        )


def test_inspect_of_a_gated_repo_whose_config_this_account_cant_read(hub_transport, models_dir):
    """PROTOCOL, inspect: the details and the file list are public, the files aren't; that's `gated`."""
    sha = "c" * 40

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/models/a/b":
            return httpx.Response(200, json={"id": "a/b", "sha": sha, "gated": "manual"})
        if path == f"/api/models/a/b/tree/{sha}":
            files = [
                {"type": "file", "path": "config.json", "size": 10},
                {"type": "file", "path": "model.safetensors", "size": 100},
            ]
            return httpx.Response(200, json=files)
        if path == f"/a/b/resolve/{sha}/config.json":
            return httpx.Response(401, headers={"X-Error-Code": "GatedRepo"})
        return httpx.Response(500)

    hub_transport(handler)
    with pytest.raises(hub.HubError) as caught:
        hub.inspect_repo(hub.HttpBackend(), "a/b", None, [], [], models_dir, None, None)
    assert caught.value.code == "gated"
    assert caught.value.message.startswith("Access denied. a/b requires approval")


# As a program ---------------------------------------------------------------------------------------------------


def test_runs_as_a_program_without_mlx(tmp_path, models_dir):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "HUGGING_FACE"))}
    env.update(HF_TOKEN_PATH=str(tmp_path / "token"), HF_HUB_OFFLINE="1")
    program = [sys.executable, "-m", "qwartz.hub", "--fake", str(FIXTURES)]
    done = subprocess.run(
        [*program, "search", "--query", "qwen3.5"], env=env, stdin=subprocess.DEVNULL, capture_output=True,
        text=True, timeout=60,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    events = [json.loads(line) for line in done.stdout.splitlines()]
    assert [e["event"] for e in events] == ["result", "result", "done"]
    usage = subprocess.run([*program, "nonsense"], env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    assert (usage.returncode, usage.stdout) == (2, b"")
    # No command imports mlx, mflux or mlx-lm.
    check = (
        "import sys; from qwartz import hub\n"
        "codes = [hub.main(['--fake', sys.argv[1], *argv.split('|')]) for argv in sys.argv[2:]]\n"
        "heavy = [m for m in ('mlx', 'mflux', 'mlx_lm', 'transformers') if m in sys.modules]\n"
        "print('exit codes', codes, 'imported', heavy, file=sys.stderr)\n"
        "sys.exit(1 if heavy or any(codes) else 0)\n"
    )
    argvs = [
        f"inspect|--repo|{DIGIFLOW}|--models-dir|{models_dir}", "search|--query|", f"scan|--models-dir|{models_dir}",
    ]  # fmt: skip
    done = subprocess.run(
        [sys.executable, "-c", check, str(FIXTURES), *argvs], env=env, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
