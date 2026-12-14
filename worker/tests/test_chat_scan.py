"""Chat models: the two built-ins, found in the models folder by their install record or by their name and
commit, and every other complete chat folder as a custom model (docs/PROTOCOL.md: Chat worker, load; Hub helper,
scan and ChatEntry). Folders hold tiny stand-in files, never real weights."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import make_chat_folder, make_model_folder

from qwartz.catalog import INSTALL_RECORD
from qwartz.protocol import ErrorCode, ProtocolError
from qwartz.registry import (
    CHAT_MODELS,
    MODEL_TYPE_TOOL_PARSERS,
    TOOL_TEMPLATE_MARKERS,
    TOOL_VOCAB_MARKERS,
    Sampling,
    find_builtin_chat_folder,
    get_chat_model,
    infers_tool_parser,
    scan_chat,
)

FIXTURES = Path(__file__).parent / "fixtures" / "hub"
DIGIFLOW = "digiflow/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit"
DIGIFLOW_SHA = "6471ad9cbc5f4de34601d52380bfc0fabdfffc7f"
DIGIFLOW_FOLDER = "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit"
PHI = "tbhrc/phi_3_5_mini_instruct_4bit"
PHI_SHA = "ba906a71b6d19447f5fc3c9bfcf115ba2e0f6fe6"
BIG, SMALL = "deepseek-v4-qwen3.5-9b", "phi-3.5-mini"
NO_WEIGHTS = "No model*.safetensors weights; mlx-lm 0.32.2 can't load this layout."
MODEL_FILE = "It needs its own Python code to run (model_file in config.json), which Qwartz never runs."

# Excerpts in the style of the two default models' templates (RECON §17), small enough to read. Qwen's writes its
# calls as `<tool_call>\n<function=…>`, the marker mlx-lm finds its `qwen3_coder` parser by.
THINKING_TEMPLATE = (
    "{%- if tools %}<|im_start|>system\n# Tools\n<tools>{% for tool in tools %}{{ tool | tojson }}{% endfor %}"
    "</tools>{%- endif %}{%- for call in message.tool_calls %}<tool_call>\n<function={{ call.name }}>\n</function>"
    "\n</tool_call>{%- endfor %}{%- if add_generation_prompt %}<|im_start|>assistant\n<think>\n{%- endif %}"
)
# Llama 3.x's: it takes `tools`, but mlx-lm 0.32.2 has no parser for the calls it writes.
LLAMA_TEMPLATE = (
    "{%- if tools is not none %}{{- 'Environment: ipython\\n' }}{%- for t in tools %}{{- t | tojson }}{%- endfor %}"
    "{%- endif %}{%- for tool_call in message.tool_calls %}{{- '<|python_tag|>{\"name\": \"' + tool_call.name + '\"}' }}"
    "{%- endfor %}"
)
PLAIN_TEMPLATE = (
    "{% for message in messages %}{% if message['role'] == 'user' %}<|user|>\n{{ message['content'] }}<|end|>\n"
    "{% endif %}{% endfor %}{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)


def install_record(repo: str, sha: str, status: str = "complete", kind: str = "chat", base: str = "qwen3_5") -> str:
    finished = "2026-12-13T10:05:00Z" if status == "complete" else None
    return json.dumps({
        "status": status, "repo": repo, "sha": sha, "kind": kind, "base": base, "include": [], "exclude": [],
        "files": {}, "pid": 4321, "started": "2026-12-13T10:00:00Z", "finished": finished,
    })  # fmt: skip


def add_commit(folder: Path, commit: str, filename: str = "config.json") -> None:
    """What `hf download --local-dir` leaves beside each file: the commit, the etag and the time, one per line."""
    metadata = folder / ".cache" / "huggingface" / "download" / f"{filename}.metadata"
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(f'{commit}\n"0123abcd"\n1765620000.0\n')


def add_marker(folder: Path) -> None:
    marker = folder / ".cache" / "huggingface" / "download" / "model-00001-of-00002.safetensors.abc.incomplete"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_bytes(b"partial")


def chat_models(models_dir: Path | None) -> dict:
    specs, _ = scan_chat(models_dir)
    return {spec.key: spec for spec in specs}


def download_size(repo: str) -> int:
    """The recorded repo's files without the `*.py` that install always leaves out (PROTOCOL, install)."""
    info = json.loads((FIXTURES / repo.replace("/", "--") / "info.json").read_text())
    return sum(s["size"] for s in info["siblings"] if not s["rfilename"].endswith(".py"))


# The built-ins ------------------------------------------------------------------------------------------------


def test_builtin_chat_models_are_the_two_defaults():
    assert list(CHAT_MODELS) == [BIG, SMALL]
    big, small = CHAT_MODELS[BIG], CHAT_MODELS[SMALL]
    assert (big.label, big.repo, big.revision, big.folder_name) == ("DeepSeek-V4 Qwen3.5 9B", DIGIFLOW, DIGIFLOW_SHA, DIGIFLOW_FOLDER)
    assert (big.thinking, big.tools, big.context_limit, big.max_tokens) == (True, True, 32768, 8192)
    assert big.sampling_think == Sampling(1.0, 0.95, 20, 0.0, 1.5, None)
    assert big.sampling_plain == Sampling(0.7, 0.8, 20, 0.0, 1.5, None)
    assert (big.resident_gb, big.role, big.custom, big.path) == (6.1, "quality", False, None)
    assert (small.label, small.repo, small.revision, small.folder_name) == ("Phi-3.5 mini", PHI, PHI_SHA, "phi_3_5_mini_instruct_4bit")
    assert (small.thinking, small.tools, small.context_limit, small.max_tokens) == (False, False, 4096, 2048)
    assert small.sampling_think is None
    assert small.sampling_plain == Sampling(0.0, None, None, None, None, None)
    assert (small.resident_gb, small.role, small.custom, small.path) == (3.7, "fast", False, None)
    # The download size: what install fetches from the pinned commit.
    assert (big.size_bytes, small.size_bytes) == (download_size(DIGIFLOW), download_size(PHI))
    assert (big.size_bytes, small.size_bytes) == (5_975_599_072, 2_152_083_759)


def test_chat_spec_to_json():
    data = CHAT_MODELS[BIG].to_json()
    assert list(data) == [
        "key", "label", "repo", "revision", "bytes", "folder_name", "thinking", "tools", "context_limit",
        "max_tokens", "sampling_think", "sampling_plain", "resident_gb", "role", "custom", "path",
    ]  # fmt: skip
    assert data["bytes"] == 5_975_599_072
    assert data["sampling_think"] == {
        "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": None,
    }  # fmt: skip
    small = CHAT_MODELS[SMALL].to_json()
    assert small["sampling_think"] is None
    assert small["sampling_plain"]["temperature"] == 0.0 and small["sampling_plain"]["top_p"] is None
    json.dumps([data, small])


def test_builtin_chat_found_by_record(models_dir):
    # Installed by Qwartz under another name (the repo's name was taken): the record says which repo it holds.
    folder = make_chat_folder(models_dir, f"{DIGIFLOW_FOLDER}--digiflow", model_type="qwen3_5",
                              files={INSTALL_RECORD: install_record(DIGIFLOW, DIGIFLOW_SHA)})  # fmt: skip
    specs, unusable = scan_chat(models_dir)
    assert [spec.key for spec in specs] == [BIG, SMALL]
    big, small = specs
    assert big.path == str(folder)
    assert big.to_json()["path"] == str(folder)
    assert (big.label, big.context_limit) == ("DeepSeek-V4 Qwen3.5 9B", 32768)  # the built-in's settings
    assert small.path is None
    assert unusable == []
    assert find_builtin_chat_folder(CHAT_MODELS[BIG], models_dir) == folder
    assert find_builtin_chat_folder(CHAT_MODELS[SMALL], models_dir) is None


def test_only_a_complete_record_for_the_repo_names_a_builtin(models_dir):
    make_chat_folder(models_dir, "still-installing", files={INSTALL_RECORD: install_record(DIGIFLOW, DIGIFLOW_SHA, "installing")})
    make_chat_folder(models_dir, "someone-else", files={INSTALL_RECORD: install_record("someone/else", "0" * 40)})
    models = chat_models(models_dir)
    assert models[BIG].path is None
    assert {"custom:still-installing", "custom:someone-else"} <= set(models)
    # A repo id in another case is the same repo on the Hub.
    phi = make_chat_folder(models_dir, "phi", model_type="phi3", files={INSTALL_RECORD: install_record(PHI.upper(), PHI_SHA)})
    assert chat_models(models_dir)[SMALL].path == str(phi)


def test_builtin_chat_found_by_folder_name_and_commit(models_dir, tmp_path):
    folder = make_chat_folder(models_dir, DIGIFLOW_FOLDER, model_type="qwen3_5")
    add_commit(folder, DIGIFLOW_SHA)
    models = chat_models(models_dir)
    assert list(models) == [BIG, SMALL]  # found as the built-in, not listed again as a custom model
    assert models[BIG].path == str(folder)
    assert find_builtin_chat_folder(CHAT_MODELS[BIG], models_dir) == folder
    # Through a link too: the path is the entry in the models folder, as the hub helper's `installed` lists it.
    target = make_chat_folder(tmp_path / "elsewhere", "phi-download", model_type="phi3")
    add_commit(target, PHI_SHA)
    (models_dir / "phi_3_5_mini_instruct_4bit").symlink_to(target)
    assert chat_models(models_dir)[SMALL].path == str(models_dir / "phi_3_5_mini_instruct_4bit")


def test_name_or_commit_alone_is_not_the_builtin(models_dir):
    other_commit = make_chat_folder(models_dir, DIGIFLOW_FOLDER, model_type="qwen3_5")
    add_commit(other_commit, "0" * 40)
    renamed = make_chat_folder(models_dir, "my-copy", model_type="qwen3_5")
    add_commit(renamed, DIGIFLOW_SHA)
    make_chat_folder(models_dir, "phi_3_5_mini_instruct_4bit", model_type="phi3")  # no download metadata at all
    models = chat_models(models_dir)
    assert models[BIG].path is None and models[SMALL].path is None
    assert set(models) == {BIG, SMALL, f"custom:{DIGIFLOW_FOLDER}", "custom:my-copy", "custom:phi_3_5_mini_instruct_4bit"}


def test_a_record_wins_over_a_name_and_a_second_copy_is_not_listed(models_dir):
    by_name = make_chat_folder(models_dir, DIGIFLOW_FOLDER, model_type="qwen3_5")
    add_commit(by_name, DIGIFLOW_SHA)
    by_record = make_chat_folder(models_dir, "zz-installed", model_type="qwen3_5",
                                 files={INSTALL_RECORD: install_record(DIGIFLOW, DIGIFLOW_SHA)})  # fmt: skip
    specs, unusable = scan_chat(models_dir)
    assert [spec.key for spec in specs] == [BIG, SMALL]
    assert specs[0].path == str(by_record)
    assert unusable == []
    # When the folder the record names is incomplete, the complete one by name is the model.
    add_marker(by_record)
    specs, unusable = scan_chat(models_dir)
    assert specs[0].path == str(by_name)
    assert [(u.name, u.problem) for u in unusable] == [("zz-installed", "Incomplete: 1 file still downloading or interrupted.")]


# Custom chat folders ----------------------------------------------------------------------------------------------


def test_other_chat_folder_is_custom(models_dir):
    folder = make_chat_folder(models_dir, "my-qwen", files={"chat_template.jinja": THINKING_TEMPLATE})
    specs, unusable = scan_chat(models_dir)
    assert [spec.key for spec in specs] == [BIG, SMALL, "custom:my-qwen"]
    assert unusable == []
    spec = specs[2]
    assert (spec.thinking, spec.tools, spec.context_limit, spec.max_tokens) == (True, True, 8192, 2048)
    assert (spec.label, spec.folder_name, spec.path) == ("my-qwen", "my-qwen", str(folder))
    assert (spec.repo, spec.revision, spec.role, spec.custom) == (None, None, None, True)
    assert spec.size_bytes == 2000  # two 1000-byte model*.safetensors shards; config and index don't count
    assert spec.resident_gb == pytest.approx(2000 / 1e9 + 0.5)
    assert spec.sampling_plain == Sampling(0.7, 0.9, None, None, None, None)
    assert spec.sampling_think == spec.sampling_plain
    data = spec.to_json()
    assert (data["key"], data["custom"], data["path"], data["bytes"]) == ("custom:my-qwen", True, str(folder), 2000)


def test_custom_chat_settings_come_from_the_template_and_config(models_dir):
    # The template in tokenizer_config.json, with neither marker: no thinking, no tools.
    make_chat_folder(models_dir, "plain", files={"tokenizer_config.json": json.dumps({"chat_template": PLAIN_TEMPLATE})})
    # Named templates (transformers' list form): `tokenizer.chat_template` is then a dict, which mlx-lm reads no tool
    # parser from, so even a tool_use template with a parser's marker gives no tools.
    named = [{"name": "default", "template": PLAIN_TEMPLATE}, {"name": "tool_use", "template": "[TOOL_CALLS]"}]
    make_chat_folder(models_dir, "named", files={"tokenizer_config.json": json.dumps({"chat_template": named})})
    # A template in transformers' additional_chat_templates folder counts too.
    make_chat_folder(models_dir, "extra", files={"additional_chat_templates/reasoning.jinja": "<think>\n"})
    # No template at all.
    make_chat_folder(models_dir, "bare")
    # A model trained for a shorter context keeps it; a qwartz.toml label names the model.
    short = make_chat_folder(models_dir, "short", files={"qwartz.toml": 'label = "Short one"\n'})
    config = json.loads((short / "config.json").read_text())
    (short / "config.json").write_text(json.dumps({**config, "text_config": {"max_position_embeddings": 2048}}))
    models = chat_models(models_dir)
    assert (models["custom:plain"].thinking, models["custom:plain"].tools) == (False, False)
    assert models["custom:plain"].sampling_think is None
    assert (models["custom:named"].thinking, models["custom:named"].tools) == (False, False)
    assert (models["custom:extra"].thinking, models["custom:extra"].tools) == (True, False)
    assert (models["custom:bare"].thinking, models["custom:bare"].tools) == (False, False)
    assert (models["custom:bare"].context_limit, models["custom:short"].context_limit) == (8192, 2048)
    assert (models["custom:short"].label, models["custom:bare"].label) == ("Short one", "bare")


def test_custom_chat_tools_only_where_mlx_lm_finds_a_tool_parser(models_dir):
    # The chat worker takes `tools` only when mlx-lm found a parser for the model's calls (PROTOCOL, chat), so a
    # template that merely mentions tools isn't enough: the app would send tools and get `unsupported` every time.
    def folder(name: str, template: str | None = None, model_type: str = "llama", **files: str) -> None:
        if template is not None:
            files["chat_template.jinja"] = template
        make_chat_folder(models_dir, name, model_type=model_type, files=files)

    folder("llama", LLAMA_TEMPLATE)
    folder("mistral", "{%- if tools %}[AVAILABLE_TOOLS]{{ tools | tojson }}[/AVAILABLE_TOOLS]{% endif %}[TOOL_CALLS]")
    folder("qwen-coder", THINKING_TEMPLATE)
    folder("json-tools", "{{ tools | tojson }}<tool_call>{{ tool_call.name }}</tool_call>")
    folder("half-gemma", "{{ tools | tojson }}<|tool_call>")  # gemma4 needs both of its markers
    # tool_parser_type in tokenizer_config.json names the parser, whatever the template.
    named_parser = {"chat_template": LLAMA_TEMPLATE, "tool_parser_type": "json_tools"}
    folder("named-parser", **{"tokenizer_config.json": json.dumps(named_parser)})
    # chat_template.jinja replaces tokenizer_config.json's template; additional templates make a dict mlx-lm can't read.
    folder("jinja-wins", PLAIN_TEMPLATE, **{"tokenizer_config.json": json.dumps({"chat_template": "[TOOL_CALLS]"})})
    folder("extra-templates", PLAIN_TEMPLATE, **{"additional_chat_templates/tool_use.jinja": "[TOOL_CALLS]"})
    folder("config-template", **{"tokenizer_config.json": json.dumps({"chat_template": "[TOOL_CALLS]"})})
    # mlx-lm's fallback: tool-call tokens in the vocabulary (LFM2.5's conversions don't name them in the template).
    vocab = {"added_tokens": [{"id": 1, "content": "<|tool_call_start|>"}, {"id": 2, "content": "<|tool_call_end|>"}]}
    folder("vocab", PLAIN_TEMPLATE, **{"tokenizer.json": json.dumps(vocab)})
    half = {"added_tokens": [{"id": 1, "content": "<|tool_call_start|>"}]}
    folder("half-vocab", PLAIN_TEMPLATE, **{"tokenizer.json": json.dumps(half)})
    # A model type whose mlx-lm module names a parser for checkpoints without one (TOKENIZER_DEFAULTS).
    folder("muse", PLAIN_TEMPLATE, model_type="muse_spark")
    tools = {key.removeprefix("custom:"): spec.tools for key, spec in chat_models(models_dir).items() if spec.custom}
    assert tools == {
        "config-template": True,
        "extra-templates": False,
        "half-gemma": False,
        "half-vocab": False,
        "jinja-wins": False,
        "json-tools": True,
        "llama": False,
        "mistral": True,
        "muse": True,
        "named-parser": True,
        "qwen-coder": True,
        "vocab": True,
    }


def test_tool_parser_rules_match_mlx_lm():
    """The registry's copy of mlx-lm 0.32.2's tool-parser inference (tokenizer_utils.py: `_infer_tool_parser`, and the
    models' TOKENIZER_DEFAULTS), checked against the installed mlx-lm in a child process: every marker group finds a
    parser alone and not without any one of its strings, mlx-lm looks for no marker the registry lacks, and the same
    templates and vocabularies get a parser from both."""
    groups = {"template": [list(g) for g in TOOL_TEMPLATE_MARKERS], "vocab": [list(g) for g in TOOL_VOCAB_MARKERS]}
    samples = [LLAMA_TEMPLATE, THINKING_TEMPLATE, PLAIN_TEMPLATE, "", "<tool_call>", "tool_call.name", "<tools>"]
    script = r"""
import ast, inspect, json, sys
from pathlib import Path
import mlx_lm
from mlx_lm import tokenizer_utils
from mlx_lm.utils import MODEL_REMAPPING

class Stub:
    def __init__(self, template, vocab):
        self.chat_template, self.vocab = template, dict.fromkeys(vocab, 0)
    def get_vocab(self):
        return self.vocab

def found(template, vocab=()):
    return tokenizer_utils._infer_tool_parser(Stub(template, vocab)) is not None

data = json.loads(sys.stdin.read())
template_groups, vocab_groups = data["groups"]["template"], data["groups"]["vocab"]
# Every string the function compares with `in chat_template` or `in vocab` (its helper _is_xtml_vocab included).
strings = {"template": set(), "vocab": set()}
for function in (tokenizer_utils._infer_tool_parser, tokenizer_utils._is_xtml_vocab):
    for node in ast.walk(ast.parse(inspect.getsource(function))):
        if isinstance(node, ast.Compare) and isinstance(node.ops[0], ast.In) and isinstance(node.left, ast.Constant):
            name = node.comparators[0].id if isinstance(node.comparators[0], ast.Name) else ""
            strings["template" if name == "chat_template" else "vocab"].add(node.left.value)
        if isinstance(node, ast.Tuple) and function is tokenizer_utils._is_xtml_vocab:
            strings["vocab"].update(e.value for e in node.elts if isinstance(e, ast.Constant))
defaults = {}
for path in sorted((Path(mlx_lm.__file__).parent / "models").glob("*.py")):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "TOKENIZER_DEFAULTS" for t in node.targets):
            parser = ast.literal_eval(node.value).get("tool_parser_type")
            if parser is not None:
                defaults[path.stem] = parser
defaults.update({k: defaults[v] for k, v in MODEL_REMAPPING.items() if v in defaults})
print(json.dumps({
    "version": mlx_lm.__version__,
    "strings": {k: sorted(v) for k, v in strings.items()},
    "alone": [found(" ".join(g)) for g in template_groups] + [found("", g) for g in vocab_groups],
    "short": [found(" ".join(g[:i] + g[i + 1:])) for g in template_groups if len(g) > 1 for i in range(len(g))]
    + [found("", g[:i] + g[i + 1:]) for g in vocab_groups for i in range(len(g))],
    "samples": [found(t) for t in data["samples"]],
    "named": found({"default": "[TOOL_CALLS]"}),
    "defaults": defaults,
}))
"""
    request = json.dumps({"groups": groups, "samples": samples})
    out = subprocess.run(
        [sys.executable, "-c", script], input=request, capture_output=True, text=True, timeout=120, check=True
    )
    mlx = json.loads(out.stdout.strip().splitlines()[-1])
    assert mlx["version"] == "0.32.2"
    assert mlx["strings"]["template"] == sorted({s for g in TOOL_TEMPLATE_MARKERS for s in g})
    assert mlx["strings"]["vocab"] == sorted({s for g in TOOL_VOCAB_MARKERS for s in g})
    assert all(mlx["alone"]) and not any(mlx["short"])
    assert mlx["samples"] == [infers_tool_parser(t, ()) for t in samples]
    assert mlx["named"] is False and infers_tool_parser(None, ()) is False
    assert mlx["defaults"] == MODEL_TYPE_TOOL_PARSERS


def test_incomplete_chat_folder_is_unusable_with_reason(models_dir):
    make_chat_folder(models_dir, "half", missing=(2,))
    add_marker(make_chat_folder(models_dir, "marked"))
    old_layout = models_dir / "old-layout"
    old_layout.mkdir()
    (old_layout / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (old_layout / "weights.00.safetensors").write_bytes(b"w")
    # The built-in's own folder, cut short: the built-in isn't installed, and the folder says why.
    builtin = make_chat_folder(models_dir, DIGIFLOW_FOLDER, model_type="qwen3_5", missing=(1,))
    add_commit(builtin, DIGIFLOW_SHA)
    specs, unusable = scan_chat(models_dir)
    assert [spec.key for spec in specs] == [BIG, SMALL]
    assert specs[0].path is None
    assert [(u.name, u.path, u.problem) for u in unusable] == [
        (DIGIFLOW_FOLDER, str(builtin), "Incomplete: 1 file missing (interrupted download?)"),
        ("half", str(models_dir / "half"), "Incomplete: 1 file missing (interrupted download?)"),
        ("marked", str(models_dir / "marked"), "Incomplete: 1 file still downloading or interrupted."),
        ("old-layout", str(old_layout), NO_WEIGHTS),
    ]
    assert find_builtin_chat_folder(CHAT_MODELS[BIG], models_dir) is None


def test_a_model_file_folder_is_unusable(models_dir):
    # It needs its own Python code, which Qwartz never runs: listed with the reason, never as a custom model.
    folder = make_chat_folder(models_dir, "custom-arch")
    config = json.loads((folder / "config.json").read_text())
    (folder / "config.json").write_text(json.dumps({**config, "model_file": "arch.py"}))
    specs, unusable = scan_chat(models_dir)
    assert "custom:custom-arch" not in [spec.key for spec in specs]
    assert [(u.name, u.problem) for u in unusable] == [("custom-arch", MODEL_FILE)]
    # Its load is still `unsupported`, as the chat worker's load says (PROTOCOL, Chat worker, load).
    with pytest.raises(ProtocolError) as info:
        get_chat_model("custom:custom-arch", "r1", models_dir)
    assert (info.value.code, info.value.request_id) == (ErrorCode.UNSUPPORTED, "r1")
    expected = "custom-arch needs its own Python code to run (model_file in config.json), which Qwartz never runs."
    assert info.value.message == expected


def test_image_folders_are_ignored_by_scan_chat(models_dir, tmp_path):
    make_model_folder(models_dir, "Qwen-Image-2.1-Heretic-mlx-4bit")
    add_marker(make_model_folder(models_dir, "z-image-turbo-half"))  # incomplete, but an image folder
    make_model_folder(models_dir, "mystery")  # an image folder the image scan can't place
    (models_dir / "notes").mkdir()  # neither kind: the image scan reports it
    (models_dir / "gone").symlink_to(tmp_path / "nowhere")
    (models_dir / "readme.txt").write_text("hello")
    make_chat_folder(models_dir, ".installing-chatty")  # a staging folder is hidden
    specs, unusable = scan_chat(models_dir)
    assert [(spec.key, spec.path) for spec in specs] == [(BIG, None), (SMALL, None)]
    assert unusable == []
    for nowhere in (None, tmp_path / "missing"):
        specs, unusable = scan_chat(nowhere)
        assert ([spec.key for spec in specs], unusable) == ([BIG, SMALL], [])


def test_an_unreadable_chat_folder_is_left_to_the_image_scan(models_dir):
    locked = make_chat_folder(models_dir, "locked")
    locked.chmod(0)
    try:
        specs, unusable = scan_chat(models_dir)
    finally:
        locked.chmod(0o755)
    assert ([spec.key for spec in specs], unusable) == ([BIG, SMALL], [])


# get_chat_model ---------------------------------------------------------------------------------------------------


def test_get_chat_model_too_big_flag(models_dir):
    folder = make_chat_folder(models_dir, DIGIFLOW_FOLDER, model_type="qwen3_5")
    add_commit(folder, DIGIFLOW_SHA)
    big = get_chat_model(BIG, "r1", models_dir)
    assert (big.key, big.path, big.resident_gb) == (BIG, str(folder), 6.1)
    assert big.to_json()["resident_gb"] == 6.1
    make_chat_folder(models_dir, "custom-one")
    custom = get_chat_model("custom:custom-one", "r2", models_dir)
    assert custom.resident_gb == pytest.approx(2000 / 1e9 + 0.5)
    assert custom.path == str(models_dir / "custom-one")


def test_get_chat_model_errors(models_dir):
    make_chat_folder(models_dir, "half", missing=(1,))
    with pytest.raises(ProtocolError) as info:
        get_chat_model(SMALL, "r1", models_dir)
    assert (info.value.code, info.value.request_id) == (ErrorCode.MODEL_MISSING, "r1")
    assert "Phi-3.5 mini isn't installed" in info.value.message
    with pytest.raises(ProtocolError) as info:
        get_chat_model("custom:half", "r2", models_dir)
    assert info.value.code == ErrorCode.BAD_REQUEST
    assert "Incomplete: 1 file missing" in info.value.message
    for key in ("custom:nothing", "nonesuch", "z-image-turbo"):
        with pytest.raises(ProtocolError) as info:
            get_chat_model(key, "r3", models_dir)
        assert (info.value.code, info.value.request_id) == (ErrorCode.BAD_REQUEST, "r3"), key
    assert "deepseek-v4-qwen3.5-9b, phi-3.5-mini" in info.value.message
    # Without a models folder the built-ins are simply not installed.
    with pytest.raises(ProtocolError) as info:
        get_chat_model(BIG, None, None)
    assert info.value.code == ErrorCode.MODEL_MISSING
