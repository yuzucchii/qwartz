# Installer and Chat (Milestones 7–8) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Models screen that searches Hugging Face and installs MLX models into the models folder with `hf download`. Then a Chat screen running local MLX LLMs in a second worker, where the big model can make images through the normal job queue, and the chat model's memory is freed while images generate.

**Architecture:**
- A one-shot Python **hub helper** (`python -m qwartz.hub`) does search, inspect, scan, whoami and install. It shares one classifier (`catalog.py`) with the workers' folder scans.
- A **second worker process** (`python -m qwartz --role chat`) runs `mlx-lm` through the existing server framework, with a per-role command table.
- The app gets a second `WorkerClient`, a `ComputeArbiter` (one GPU user at a time, which also applies the memory rule), and a `ChatModel` that drives the agent loop through `JobQueue`.

**Tech Stack:**
- Worker: Python 3.13, mlx 0.32.5, mflux 0.24.0, **mlx-lm 0.32.2 (new)**, huggingface_hub 1.33.0, pytest.
- App: Swift 6 (strict concurrency), SwiftUI, SwiftData, Swift Testing, XcodeGen.

**Spec:** `docs/superpowers/specs/2026-12-13-installer-chat-design.md` (approved 2026-12-13: "OK. build it"). Read it before any task. Section letters (A–H) below refer to it.

## Global Constraints

- PROTOCOL.md is the single source of truth: change it first (Task 1), then the worker, then Swift.
- Automated tests never load real weights and never touch the network. Use the fake engines, the fake hub backend and the fake `hf`.
- Never read, print, log or commit `/Users/yuzu/qwartz.nosync/.env`. No real name, email or token in any fixture.
- Default chat models, pinned:
  - `digiflow/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit` @ `6471ad9cbc5f4de34601d52380bfc0fabdfffc7f`, 5,975,599,072 B;
  - `tbhrc/phi_3_5_mini_instruct_4bit` @ `ba906a71b6d19447f5fc3c9bfcf115ba2e0f6fe6`, 2,152,174,857 B.
- Add `mlx-lm==0.32.2` with an exact pin. mlx, mflux and transformers must not move: check that `uv.lock` adds only `mlx-lm`.
- Launch Python processes with the venv interpreter directly, never through a shell or `uv`. Run `hf` as `python -m huggingface_hub.cli.hf`.
- Strip `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` and `HUGGING_FACE_API` from every child's environment. Add back only the Settings token, as `HF_TOKEN`, for the hub helper and the image worker.
- Installs go to `<models>/.installing-<name>` and are renamed to `<models>/<name>` only when complete. Qwartz removes only folders whose `.qwartz-install.json` says `"status": "complete"`, and never a symlink.
- Chat and image generation never use the GPU at the same time (`ComputeArbiter`).
- Commands: `cd worker && uv run --frozen pytest`; `xcodegen generate`; `xcodebuild -project Qwartz.xcodeproj -scheme Qwartz -destination 'platform=macOS' -derivedDataPath build/DerivedData test`. After adding Swift files, run `xcodegen generate` again.
- Swift tests: Swift Testing, `@MainActor` suites as in `AppFlowTests`, `TestSupport` helpers, temporary folders only, `QWARTZ_NO_AUTOSTART=1`. Nothing writes to the user's Trash, caches, Preferences or models folder.
- Copy rules: user-facing text is plain and specific. Error messages say what happened and what to do.
- Commit after each task on `main`, with a message that says what the task delivered. Never stage `.env`.

## Review Focus

1. **Tool arguments and tool schemas must keep their keys.** `JSONEncoder`/`JSONDecoder` apply the snake_case strategies to dictionary keys too. A `negativePrompt` or `additionalProperties` key must reach the worker byte-for-byte, and come back the same way in `tool_call` events. Test: `ChatProtocolTests.toolArgumentKeysSurviveTheWire` (Task 13).
2. **A worker line that can't be decoded but carries a request id must fail that request.** Today it hangs the request forever, and a hung work command leaves `activeWork` set, after which every work command gets `busy`. Test: `WorkerClientTests.anUnreadableReplyFailsItsRequest` (Task 6).
3. **A user's own half-finished `hf download` folder must not be selectable.** That means `.incomplete` files, or shards missing from an index. Tests: `test_catalog.py::test_incomplete_markers_make_a_folder_incomplete` and `test_custom_models.py::test_half_downloaded_image_folder_is_unusable` (Tasks 2–3).
4. **Killing the app mid-install** (stdin EOF) must pause the install, not orphan `hf`. A second Resume must not run two `hf` processes on one folder. Tests: `test_hub_install.py::test_stdin_eof_pauses` and `test_resume_stops_a_live_helper_first` (Task 5).
5. **The agent's own image must not deadlock** behind its chat lease, and a chat-worker crash must not drop the image queue. Tests: `ArbiterTests.agentImageDoesNotWaitOnItsOwnTurn` and `ChatModelTests.chatWorkerCrashLeavesImageQueueIntact` (Tasks 14–15).

---

## File map

Worker (`worker/src/qwartz/`):
- `catalog.py` (new): repo classification, folder inspection (kind, completeness, install record), name-only identification, mlx-lm model types, fit label.
- `registry.py` (modify): `resident_gb`/`peak_gb` on `ModelSpec`; `ChatModelSpec`, `CHAT_MODELS`, `scan_chat`, `get_chat_model`; `scan_custom` uses `catalog` (skips chat folders, real completeness).
- `hub.py` (new): the CLI and the `scan`, `search`, `inspect`, `whoami` and `parse` commands; `HubBackend`, `HttpBackend`, `FixtureBackend`.
- `hub_install.py` (new): the `install` command.
- `protocol.py` (modify): role command tables; chat params; new error codes; `error_event(..., **extra)`.
- `server.py` (modify): role-aware dispatch; chat work commands.
- `chat_engine.py` (new): `ChatEngine` ABC, `ChatContext`, `ChatResult`.
- `chat_text.py` (new): `ChatTextRouter`, which splits reasoning and answer and extracts tool calls from streamed text.
- `engine_chat_fake.py` (new): `FakeChatEngine`.
- `engine_mlxlm.py` (new): `MlxChatEngine`.
- `__main__.py` (modify): `--role image|chat`; the `--engine` choices depend on the role.

Worker tests: `tests/test_catalog.py`, `tests/test_chat_scan.py`, `tests/test_hub.py`, `tests/test_hub_install.py`, `tests/fake_hf.py` (a script, not a test), `tests/fixtures/hub/…`, `tests/test_roles.py`, `tests/test_chat_server.py`, `tests/test_chat_text.py`, `tests/test_engine_mlxlm.py`. Additions go into `tests/test_custom_models.py`.

App (`app/Qwartz/`):
- `Hub/HubProtocol.swift`, `Hub/HubClient.swift`, `Hub/TokenStore.swift` (new).
- `Models/ModelLibrary.swift` (new): the Models screen's state.
- `Models/ComputeArbiter.swift` (new).
- `Models/ChatStore.swift` (new): the SwiftData `ChatThread` and `ChatMessage`.
- `Models/ChatModel.swift` (new): the agent loop.
- `Models/ImageTool.swift` (new): the tool schema, argument parsing and jobs.
- `Worker/WorkerProtocol.swift`, `Worker/WorkerClient.swift`, `Models/AppModel.swift`, `Models/JobQueue.swift`, `Models/AppSettings.swift`, `Models/History.swift`, `Models/SystemMonitor.swift` (modify).
- `Views/ModelsView.swift`, `Views/ChatView.swift` (new); `Views/ContentView.swift`, `Views/SettingsView.swift`, `Views/WorkerLogView.swift`, `QwartzApp.swift` (modify).

App tests (`app/QwartzTests/`): `HubClientTests.swift`, `ModelLibraryTests.swift`, `ChatProtocolTests.swift`, `ChatWorkerTests.swift`, `ArbiterTests.swift`, `ChatModelTests.swift` (new). Additions go into `WorkerClientTests.swift`, `ViewSmokeTests.swift`, `SettingsTests.swift`, `HistoryTests.swift` and `TestSupport.swift`.

---

# Milestone 7: installer

### Task 1: Protocol docs first, RECON §17, and the mlx-lm dependency

**Files:**
- Modify: `docs/PROTOCOL.md`, `docs/RECON.md`, `worker/pyproject.toml`, `worker/uv.lock`

**Interfaces:**
- Produces: the written contracts every later task implements: the "Hub helper" and "Chat worker" sections, and the new error codes.

- [ ] **Step 1: Write PROTOCOL.md §"Hub helper (one-shot, `python -m qwartz.hub`)"**
  - **Invocation:** `python -m qwartz.hub [--fake FIXTURES_DIR] <command> [options]`. Each stdout line is one JSON object `{"event": ..., ...}` (no `v` or `id`; one process per call). Logs go to stderr. Exit 0 on success; exit 1 after an `error` line.
  - **Commands and their events:**
    - `scan --models-dir D` → one `{"event":"scan","installed":[Installed],"paused":[Paused],"builtin_image":[BuiltinImage],"chat_models":[ChatEntry],"chat_unusable":[{"name","path","problem"}]}`. `chat_models` always holds the two built-in chat models (installed or not) and then every usable custom chat folder (`registry.scan_chat`).
    - `search --query Q [--kind any|chat|image] [--sort downloads|likes|updated|trending] [--limit N≤100]` → `{"event":"result",…Result}` × n, then `{"event":"done","count":n}`.
    - `inspect --repo R [--revision REV] [--include P]… [--exclude P]… [--models-dir D]` → `{"event":"inspection",…Inspection}`.
    - `install --repo R --revision SHA --models-dir D [--name N] [--include P]… [--exclude P]…` → `{"event":"plan",…}`, then `{"event":"progress","done":int,"total":int,"bytes_per_s":float}`, then `{"event":"installed","path":str,"name":str,"bytes":int}` or `{"event":"paused","done":int,"total":int}`. A pause exits 0.
    - `whoami` → `{"event":"whoami","user":str|null,"source":"settings"|"login"|"none"}`.
    - `parse` (the text on stdin, never in argv) → `{"event":"parsed","repo":str|null,"revision":str|null,"include":[…],"exclude":[…],"ignored":[str]}`.
  - **Errors:** `{"event":"error","code":C,"message":M}`, where C is one of `bad_request`, `not_found`, `gated`, `network`, `disk_full`, `already_installed`, `unsupported`, `download_failed` or `internal`.
  - **Object shapes** (field names exact):
    - **Classification:** `kind` (`chat|image|unsupported|check`), `reason`, `notes[]`, `base`, `bits`, `builtin`.
    - **Result:** `repo`, `downloads`, `likes`, `last_modified`, `library`, `pipeline_tag`, `gated`, `params`, `classification`.
    - **Inspection:** `repo`, `sha`, `classification`, `files:[{"path","size"}]`, `total_bytes`, `folder_name`, `fit` (`fits|tight|too_big`), `license`, `gated`, `command` (the exact string of the `hf download` line with the final folder).
    - **Installed:** `name`, `path`, `kind` (`image|chat|unknown`), `usable`, `problem`, `size_bytes`, `symlink`, `installed_by_qwartz`, `repo`, `sha`, `builtin`, `label`.
    - **Paused:** `name`, `path`, `repo`, `sha`, `done_bytes`, `total_bytes`, `pid_alive`.
    - **BuiltinImage:** `key`, `label`, `repo`, `bytes`, `cached`.
    - **ChatEntry:** the `ChatModelSpec.to_json` fields (Task 3) plus `installed` (bool) and `path` (str|null).
- [ ] **Step 2: Write PROTOCOL.md §"Chat worker" (`python -m qwartz --role chat --engine mlxlm|fake`)**
  - The envelope and concurrency are the image worker's.
  - **Commands:**
    - immediate: `hello`, `stats`, `cancel`;
    - work: `load {model}`, `unload`, `chat {…ChatParams}`;
    - and `shutdown`.
  - **`ready`:** `{protocol, pid, role:"chat", engine, mlx, mlx_lm, python, chip, ram_gb, gpu_working_set_gb, models_dir}`, with no `families`. The image worker's `ready` gains `role:"image"`.
  - **`loaded` (chat):** `{model, checkpoint:<folder path>, bits, lazy:false, context_limit}`.
  - **ChatParams:**
    - `model` (key);
    - `messages[]` of `{role: system|user|assistant|tool, content: str, reasoning_content?: str, tool_calls?: [{id, name, arguments: object}], tool_call_id?: str}`;
    - `tools?: [OpenAI-style function objects]`;
    - `think: bool`;
    - `sampling?: {temperature, top_p, top_k, min_p, presence_penalty, repetition_penalty}` (each nullable);
    - `max_tokens` (1–32768);
    - `context_limit` (256–131072);
    - `cache_key?: str`.
  - **Events:** `prompt_progress {done,total}`; `chat_delta {channel:"reasoning"|"answer", text}`; `tool_call {call_id, name, arguments: object}`; `tool_call_error {raw, reason}`; and the terminal `chat_done {finish_reason: stop|length|tool_calls|cancelled, prompt_tokens, generation_tokens, prompt_tps, generation_tps, peak_memory}`.
  - **Rules:**
    - a `tool_call` or `tool_call_error` always ends the turn (`finish_reason: tool_calls`);
    - after `cancel`, the terminal event is `chat_done` with `cancelled`;
    - `stats` reports `{model, checkpoint, mlx_active_gb, mlx_cache_gb, mlx_peak_gb}`.
- [ ] **Step 3: Extend the PROTOCOL.md Errors table** with `unsupported` (tools sent to a model without tool calling), `too_big` (the model can't fit this Mac's working set) and `context_full` (the error event also carries `prompt_tokens` and `limit`).
- [ ] **Step 4: Add RECON.md §17 "Chat and installer recon (2026-12-13)"** before Appendix A.
  - Condense the facts in the spec's Constraints, with sources, from the recon reports in `/private/tmp/claude-501/s/987757438396/scratchpad/report-*.md` and `builder-*.md`.
  - Leave a "Measured" subsection marked *pending (Tasks 9 and 17)*.
- [ ] **Step 5: Add the dependency.** Run `cd worker && uv add 'mlx-lm==0.32.2'`. Then `git diff worker/uv.lock | grep '^+name'` should show only `mlx-lm`, and `uv run --frozen python -c "import mlx_lm, mlx.core as mx; print(mlx_lm.__version__, mx.__version__)"` should print `0.32.2 0.32.5`.
- [ ] **Step 6: Run `cd worker && uv run --frozen pytest`.** Expected: all pass (no behaviour change yet).
- [ ] **Step 7: Commit:** `git add docs/PROTOCOL.md docs/RECON.md worker/pyproject.toml worker/uv.lock && git commit -m "PROTOCOL: hub helper and chat worker; RECON §17; add mlx-lm 0.32.2"`

### Task 2: `catalog.py`, one classifier for repos and folders

**Files:**
- Create: `worker/src/qwartz/catalog.py`, `worker/tests/test_catalog.py`, `worker/tests/fixtures/hub/` (API JSON fixtures)
- Modify: `worker/src/qwartz/registry.py` (move the name-only part of `_identify` into `catalog.identify_by_name` and call it from `_identify`)

**Interfaces:**
- Produces:
  - `RepoFile(path: str, size: int)`.
  - `RepoMeta(repo, sha: str|None, library: str|None, tags: tuple[str,...], pipeline_tag: str|None, gated: str|None ("auto"/"manual"; the Hub's `false` becomes None), files: tuple[RepoFile,...]|None, config: dict|None, license: str|None, downloads: int|None, likes: int|None, last_modified: str|None, params: int|None)`.
  - `RepoMeta.from_api(d: dict) -> RepoMeta`, from a `/api/models` dict (list or info).
  - `Classification(kind: str, reason: str|None, notes: tuple[str,...], base: str|None, bits: int|None, builtin: str|None)` with `.to_json()`.
  - `classify_repo(meta: RepoMeta) -> Classification`.
  - `identify_by_name(name: str) -> str`, which raises `NotIdentified(reason)`.
  - `mlx_lm_model_types() -> frozenset[str]`.
  - `FolderInfo(kind: "image"|"chat"|"unknown", complete: bool, missing: tuple[str,...], problem: str|None, record: dict|None, size_bytes: int, model_type: str|None)`.
  - `inspect_folder(folder: Path) -> FolderInfo`.
  - `fit_label(kind: str, weight_bytes: int, ram_bytes: int, working_set_bytes: int, peak_gb: float|None = None) -> str`.
  - `INSTALL_RECORD = ".qwartz-install.json"`.

- [ ] **Step 1: Record the fixtures.**
  - Copy real `/api/models/<repo>?blobs=true` JSON for both default chat repos, `mflux-community/z-image-turbo-mflux-q4`, one GGUF repo tagged `mlx`, one bitsandbytes repo, one unsupported `model_type` and one bf16 repo into `worker/tests/fixtures/hub/<org>--<name>/info.json`. Use anonymous curl; the files must hold no token, name or email.
  - Copy small `config.json` files to `.../files/config.json`.
  - Keep each fixture under 200 KB: trim `siblings` to what the tests need.
- [ ] **Step 2: Write the failing tests** in `tests/test_catalog.py`:
  - `test_default_big_chat_model_is_chat_vlm_note`: `kind == "chat"`, `base == "qwen3_5"`, `bits == 4`, `"Vision part unused" in notes`, `builtin == "deepseek-v4-qwen3.5-9b"`.
  - `test_phi_is_chat_despite_transformers_library`: `kind == "chat"`, `bits == 4`, `builtin == "phi-3.5-mini"`.
  - `test_gguf_tagged_mlx_is_unsupported`: `kind == "unsupported"` and the reason starts `"GGUF needs llama.cpp"`.
  - `test_mflux_repo_is_image_with_base`: z-image → `kind == "image"`, `base == "z-image-turbo"`, `builtin == "z-image-turbo"`.
  - `test_bitsandbytes_is_unsupported`: the reason contains `"bitsandbytes"`.
  - `test_unknown_model_type_is_unsupported`: the reason equals `"mlx-lm 0.32.2 doesn't support model type 'nonesuch'."`.
  - `test_awq_is_chat_converted_at_load`: notes contain `"Converted at load, untested in Qwartz"`.
  - `test_search_meta_without_files_or_config_is_check`: `kind == "check"`.
  - `test_supported_type_without_model_safetensors_is_unsupported`: `model_type` `llama`, files `weights.00.safetensors` and `config.json` → `kind == "unsupported"`, reason `"No model*.safetensors weights; mlx-lm 0.32.2 can't load this layout."` (PROTOCOL rule 6). A repo with known files, no mflux layout and no `model_type` → `unsupported` (rule 7).
  - `test_gated_false_becomes_none`: `RepoMeta.from_api({"gated": False, …}).gated is None`; `"manual"` stays.
  - `test_mlx_lm_model_types_include_defaults_without_importing_mlx`: `{"qwen3_5", "phi3"} <= types` and `"mlx" not in sys.modules` after the call (run it in a subprocess with `-I`).
  - `test_identify_by_name_matches_registry_rules`: `"Qwen-Image-2.1-Heretic-mlx-4bit" → "qwen-image-2.1"`; a ControlNet name raises `NotIdentified`.
  - `test_inspect_folder_chat_complete` / `test_inspect_folder_chat_missing_shard`: index `weight_map` names `model-00002-of-00002.safetensors`, which is absent → `complete is False` and `missing == ("model-00002-of-00002.safetensors",)`.
  - `test_incomplete_markers_make_a_folder_incomplete`: `.cache/huggingface/download/x.safetensors.abc.incomplete` exists → `complete is False` and `problem == "Incomplete: 1 file still downloading or interrupted."`.
  - `test_old_empty_marker_is_ignored_only_while_no_lock_is_held`: an empty marker with its mtime set two hours back (`os.utime`) → complete. The same marker while a child process holds an exclusive `flock` on `x.safetensors.lock` in that folder → incomplete.
  - `test_chat_folder_without_model_safetensors_cannot_load`: `config.json` with `model_type: "llama"` and only `weights.00.safetensors` → `kind == "chat"` and `problem == "No model*.safetensors weights; mlx-lm 0.32.2 can't load this layout."`.
  - `test_inspect_folder_image_uses_component_indexes`: a component index naming a missing shard → incomplete. An empty `weight_map`, as in conftest's `make_model_folder`, → complete.
  - `test_install_record_sets_kind`: a record with `"kind":"chat","status":"complete"` wins over the name rules.
  - `test_fit_label_thresholds_16gb`: chat 5.04e9 on 16 GiB RAM / 12.7e9 → `"fits"`; 9e9 → `"tight"`; 13e9 → `"too_big"`; image peak_gb=15.0 → `"too_big"`; image peak_gb=6.6 → `"fits"`.
- [ ] **Step 3: Run `cd worker && uv run --frozen pytest tests/test_catalog.py -q`.** Expected: FAIL (module missing).
- [ ] **Step 4: Implement `catalog.py`.**
  - **Classification:** the rules in spec A, "Classification", in order. `builtin` comes from matching `meta.repo` against `registry.MODELS` and `registry.CHAT_MODELS` checkpoints (Task 3 adds `CHAT_MODELS`; until then, guard with `getattr(registry, "CHAT_MODELS", {})`).
  - **`mlx_lm_model_types()`:** use `importlib.util.find_spec("mlx_lm")` to get the package folder, list `models/*.py` stems (minus `base`, `cache`, `rope_utils`, `switch_layers` and other non-model helpers that don't define `class Model`), and add the keys of `MODEL_REMAPPING` parsed from `mlx_lm/utils.py` with `ast`. Cache the result with `functools.cache`.
  - **Chat folder:** no mflux component layout, and `config.json` has a `model_type` in those types. Without top-level `model*.safetensors` it is a chat folder with the problem above.
  - **Markers:** follow PROTOCOL `models`, Completeness: an empty marker over an hour old is ignored only while no `*.lock` in its folder is held (non-blocking `flock` on an `O_RDONLY` descriptor, released at once; never create a `.lock`).
  - **Image folder:** `transformer/`, `vae/` and `text_encoder/` exist, or the install record says image.
  - **Thresholds for `fit_label` (chat):** `fits` ≤ 0.5 × RAM, `tight` ≤ working set, else `too_big`. Image: `peak_gb*1e9` ≤ working set → `fits`, else `too_big`.
- [ ] **Step 5: Make `registry._identify` call `catalog.identify_by_name`** for its name step, then run `uv run --frozen pytest -q`. Expected: all pass, including the existing `test_custom_models.py`.
- [ ] **Step 6: Commit:** `git add worker/src/qwartz/catalog.py worker/src/qwartz/registry.py worker/tests/test_catalog.py worker/tests/fixtures && git commit -m "catalog: one classifier for Hugging Face repos and model folders"`

### Task 3: Registry: memory figures, chat models, and stricter scans

**Files:**
- Modify: `worker/src/qwartz/registry.py`, `worker/tests/test_custom_models.py`
- Create: `worker/tests/test_chat_scan.py`

**Interfaces:**
- Consumes: `catalog.inspect_folder`, `catalog.INSTALL_RECORD`.
- Produces:
  - `ModelSpec.resident_gb: float|None = None` and `peak_gb: float|None = None`, both in `to_json` as `resident_gb` and `peak_gb`. Values: z-image-turbo 2.3/6.6; qwen-image-2.1-turbo 10.0/15.0; qwen-image-2.1 10.3/15.0.
  - `Sampling(temperature: float|None, top_p: float|None, top_k: int|None, min_p: float|None, presence_penalty: float|None, repetition_penalty: float|None)` with `to_json()`.
  - `ChatModelSpec(key, label, repo: str|None, revision: str|None, size_bytes: int, folder_name: str, thinking: bool, tools: bool, context_limit: int, max_tokens: int, sampling_think: Sampling|None, sampling_plain: Sampling, resident_gb: float, role: str|None, custom: bool = False, path: str|None = None)`.
  - `ChatModelSpec.to_json() -> dict`, with keys `key, label, repo, revision, bytes, folder_name, thinking, tools, context_limit, max_tokens, sampling_think, sampling_plain, resident_gb, role, custom, path`.
  - `CHAT_MODELS: dict[str, ChatModelSpec]`.
  - `scan_chat(models_dir: Path|None) -> tuple[list[ChatModelSpec], list[Unusable]]`.
  - `get_chat_model(key: str, request_id: str|None, models_dir: Path|None) -> ChatModelSpec`.
  - `find_builtin_chat_folder(spec, models_dir) -> Path|None`.

- [ ] **Step 1: Write the failing tests.**
  - `test_chat_scan.py::test_builtin_chat_found_by_record`: a folder with a complete record for the digiflow repo → `scan_chat` returns `deepseek-v4-qwen3.5-9b` with `path` set.
  - `test_builtin_chat_found_by_folder_name_and_commit`: no record; the folder name equals the repo name, and `.cache/huggingface/download/config.json.metadata`'s first line is the pinned sha → found.
  - `test_other_chat_folder_is_custom`: `custom:<name>`, `thinking` true when the chat template contains `<think>`, `tools` true when it contains `tools`, `context_limit == 8192`, `max_tokens == 2048`.
  - `test_incomplete_chat_folder_is_unusable_with_reason`.
  - `test_image_folders_are_ignored_by_scan_chat`.
  - `test_custom_models.py::test_chat_folders_are_not_listed_unusable`: `scan_custom` neither lists the two chat folders nor reports them as unusable.
  - `test_half_downloaded_image_folder_is_unusable`: a `.incomplete` marker → `Unusable` with the problem `"Incomplete: 1 file still downloading or interrupted."`.
  - `test_models_json_has_memory_figures`: `MODELS["z-image-turbo"].to_json(...)["peak_gb"] == 6.6`.
  - `test_get_chat_model_too_big_flag`: the spec's `resident_gb` is exposed (the too-big check itself is in Task 11).
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** `CHAT_MODELS` holds exactly two entries:
  - `deepseek-v4-qwen3.5-9b`:
    - label "DeepSeek-V4 Qwen3.5 9B", repo and sha above, `folder_name="DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit"`;
    - thinking=True, tools=True, context_limit=32768, max_tokens=8192;
    - sampling_think=(1.0, 0.95, 20, 0.0, 1.5, None), sampling_plain=(0.7, 0.8, 20, 0.0, 1.5, None);
    - resident_gb=6.1, role="quality".
  - `phi-3.5-mini`:
    - label "Phi-3.5 mini", `folder_name="phi_3_5_mini_instruct_4bit"`;
    - thinking=False, tools=False, context_limit=4096, max_tokens=2048;
    - sampling_think=None, sampling_plain=(0.0, None, None, None, None, None);
    - resident_gb=3.7, role="fast".

  Custom chat specs: `resident_gb` = the safetensors bytes / 1e9 + 0.5; sampling_plain=(0.7, 0.9, None, None, None, None); sampling_think the same when thinking.

  `scan_custom` skips any folder that `inspect_folder` calls `chat`, and turns an incomplete image folder into `Unusable`.
- [ ] **Step 4: Run `uv run --frozen pytest -q`.** Expected: all pass.
- [ ] **Step 5: Commit:** `git commit -am "registry: chat model specs, memory figures, stricter folder completeness"` (with the new test file added).

### Task 4: Hub helper: `scan`, `search`, `inspect`, `whoami`, `parse`

**Files:**
- Create: `worker/src/qwartz/hub.py`, `worker/tests/test_hub.py`

**Interfaces:**
- Consumes: `catalog.*`, `registry.MODELS/CHAT_MODELS/scan_chat`, `downloads.is_complete`.
- Produces:
  - `main(argv) -> int`, the entry for `python -m qwartz.hub` (with a `__name__ == "__main__"` guard). It writes events through `emit(event: str, **fields)` to the original stdout (reuse `__main__.protect_stdout`).
  - `HubBackend` (Protocol):
    - `list_models(search, sort, limit) -> list[dict]`;
    - `model_info(repo, revision) -> dict` (must include `sha`);
    - `tree(repo, sha) -> list[RepoFile]`;
    - `small_file(repo, sha, path) -> dict|None` (JSON, ≤ 5 MB, never written into the HF cache);
    - `whoami() -> dict|None`.
  - `HttpBackend` (HfApi plus `get_session()` with `build_hf_headers()`) and `FixtureBackend(root: Path)`.
  - `parse_pasted(text: str) -> Pasted(repo, revision, include, exclude, ignored)`.
  - `folder_name_for(repo: str, models_dir: Path) -> str`: the repo's name, or `<name>--<author>` when the name is taken by a different repo (decided by the record or by the `.cache/huggingface` commit).
  - `hf_command_line(repo, sha, include, exclude, local_dir) -> list[str]`.
  - `inspect` and `search` take `--ram-bytes N` and `--working-set-bytes N` for the fit label. The app always passes both (RAM from `ProcessInfo`, the working set from the image worker's `ready`, else 0.74 × RAM). Without them the helper uses `os.sysconf` RAM and 0.74 × RAM. The helper never imports mlx.

- [ ] **Step 1: Write the failing tests** (run `main([...])` in-process with `capsys`; use the `--fake` fixtures):
  - `test_search_emits_results_then_done`: `search --query qwen3.5 --limit 5` → n `result` events with `classification.kind`, then `done` with `count == n`.
  - `test_search_kind_chat_filters`: `--kind chat` leaves out `image` and `unsupported` results.
  - `test_search_estimates_bytes_per_dtype`: the digiflow result has `bytes == 5950061024` (bits from the trimmed config or the name, group 64), `fit == "fits"` and `gated is None`; an mflux result's `fit` comes from its base's `peak_gb`.
  - `test_inspect_default_chat_model`: `sha == "6471ad9c…"`, `total_bytes` equals the summed fixture sizes minus the `*.py` files, `folder_name == "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit"`, `fit == "fits"` (with `--ram-bytes 17179869184 --working-set-bytes 12713115648`, test-only flags), and `command == "hf download digiflow/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit --revision 6471ad9cbc5f4de34601d52380bfc0fabdfffc7f --exclude '*.py' --local-dir '<models>/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit'"`.
  - `test_inspect_honours_include_exclude`.
  - `test_inspect_unknown_repo_is_not_found_exit_1`.
  - `test_scan_lists_installed_paused_and_builtins`: `chat_models` starts with the two built-ins; it covers a complete installed chat folder, a user symlink folder, a paused `.installing-x` with a record whose `pid` is a live process but whose `.qwartz-install.lock` nobody holds (`pid_alive` false), a second paused folder whose lock a child process holds (`pid_alive` true), and `builtin_image` `cached` taken from a monkeypatched `downloads.is_complete`.
  - `test_whoami_none_without_token_file` and `test_whoami_source_settings_when_HF_TOKEN_set` (fake backend, synthetic user).
  - `test_parse_pasted_variants`, a table:
    - `"digiflow/X"` → repo;
    - `"https://huggingface.co/digiflow/X/tree/main"` → repo;
    - `"hf download a/b --revision abc --include '*.json' --exclude '*.md' --local-dir ~/x --quiet"` → repo, revision, include and exclude, with `ignored == ["--local-dir ~/x", "--quiet"]`;
    - `"huggingface-cli download a/b"` → repo;
    - `"HF_TOKEN=hf_<34 letters> hf download a/b --token=hf_<34 letters>"` → repo `a/b`, `ignored == ["HF_TOKEN=***", "--token=***"]`;
    - `"hf download --repo-type dataset a/b"`, `"https://huggingface.co/datasets/a/b"` and `"https://huggingface.co/spaces/a/b"` → `bad_request`;
    - garbage → `bad_request`.
  - `test_parse_reads_stdin`: `main(["parse"])` with `sys.stdin` monkeypatched to the text → `parsed`; `parse` takes no `--text` option.
  - `test_no_token_in_any_output`: with `HF_TOKEN=hf_test_secret`, no stdout or stderr line contains `hf_test_secret`.
- [ ] **Step 2: Run `uv run --frozen pytest tests/test_hub.py -q`.** Expected: FAIL.
- [ ] **Step 3: Implement `hub.py`.**
  - **`parse`** reads its text from stdin to EOF (PROTOCOL `parse`), never from argv, and redacts token forms in `ignored`.
  - **Search** calls `list_models(search=Q, filter="mlx", sort=…, limit=…, expand=[downloads, likes, lastModified, library_name, pipeline_tag, tags, gated, safetensors, config])`; `updated` maps to `last_modified`.
  - **`whoami` source:** `settings` if `HF_TOKEN` is in the environment (the app sets it only from Settings, since all inherited token variables are stripped); `login` if `huggingface_hub.get_token()` finds the file; else `none`.
  - **Network errors** map to `network`; HTTP 401/403 to `gated`; 404 to `not_found`.
- [ ] **Step 4: Run the tests.** Expected: PASS. Then run the whole suite.
- [ ] **Step 5: Commit:** `git add worker/src/qwartz/hub.py worker/tests/test_hub.py worker/tests/fixtures && git commit -m "hub helper: search, inspect, scan, whoami and pasted-line parsing"`

### Task 5: Hub helper: `install`

**Files:**
- Create: `worker/src/qwartz/hub_install.py`, `worker/tests/test_hub_install.py`, `worker/tests/fake_hf.py`
- Modify: `worker/src/qwartz/hub.py` (wire up the `install` subcommand)

**Interfaces:**
- Consumes: `HubBackend.tree/model_info`, `folder_name_for`, `hf_command_line`, `catalog.INSTALL_RECORD`.
- Produces:
  - `install(backend, repo, sha, models_dir, name=None, include=(), exclude=(), emit=…, hf_command: list[str]|None=None, stdin=sys.stdin.buffer) -> int`.
  - The record schema `{"status":"installing"|"complete","repo","sha","kind","base","include","exclude","files":{path:size},"pid":int,"started":iso,"finished":iso|null}`.
  - `QWARTZ_HF_COMMAND`: a JSON list. When set, it replaces `[sys.executable, "-m", "huggingface_hub.cli.hf"]` (tests only).

- [ ] **Step 1: Write `tests/fake_hf.py`.**
  - It accepts `download REPO --revision SHA --local-dir DIR [--include …] [--exclude …] --format json`.
  - It reads `FAKE_HF_PLAN`, a JSON file of `{"files":{path:size}, "chunk":int, "delay":float, "fail":null|"gated"|"midway"}`.
  - For each file, it grows `DIR/.cache/huggingface/download/<path>.<n>.incomplete` chunk by chunk, printing `\rDownloading (incomplete total...): <done>B / <total>B` to stderr, then renames it into place.
  - On SIGTERM it exits 143, leaving the current `.incomplete`.
  - `fail="gated"` prints `Error: Access denied. This repository requires approval.` and exits 1.
  - At the end it prints `{"path": DIR}` to stdout.
- [ ] **Step 2: Write the failing tests** (in-process `install(...)` with `FixtureBackend` and `QWARTZ_HF_COMMAND=[sys.executable, fake_hf.py]`):
  - `test_record_written_before_hf_runs`: the plan event comes after `.installing-<name>/.qwartz-install.json` exists with `status=installing` and `pid=os.getpid()`.
  - `test_progress_then_installed_and_renamed`: `done` is monotonic, the last progress has `done == total`, the `installed` path is `<models>/<name>`, the staging folder is gone, and the record says `complete`.
  - `test_sigterm_pauses_and_resume_fetches_only_missing`: the helper runs as a subprocess, gets SIGTERM after the first file, emits `paused` and exits 0. No `*.incomplete` is left. A second run downloads only the missing files (fake_hf logs which files it wrote).
  - `test_stdin_eof_pauses`: closing the helper's stdin mid-download → `paused`, and the fake hf process is gone (check with `os.kill(pid, 0)` → `ProcessLookupError`).
  - `test_stdin_that_is_not_a_pipe_is_not_watched`: the helper as a subprocess with `stdin=subprocess.DEVNULL` runs to `installed` (a run by hand must not pause at once).
  - `test_resume_stops_a_live_helper_first`: a stand-in helper, a child started with `process_group=0` that takes an exclusive `flock` on `.installing-<name>/.qwartz-install.lock`, writes its pid there and sleeps → it is terminated (`child.wait(5) == -signal.SIGTERM`) before the new hf starts (fake hf logs its start time).
  - `test_resume_never_signals_an_unrelated_pid`: the record's `pid` and the lock file's pid are a live `sleep 60` started with `process_group=0` that doesn't hold the lock → the install runs to `installed` and the `sleep` is still running.
  - `test_lock_outlives_a_killed_helper`: SIGKILL the helper subprocess alone (`os.kill`, not `killpg`) mid-download → the staging lock is still held, because fake hf inherited it. A resume stops the orphaned fake hf (`killpg` on the dead helper's pid) and runs to `installed`.
  - `test_leftover_incomplete_is_swept`: the staging folder holds its record and a non-empty `.cache/huggingface/download/x.safetensors.deadbeef.incomplete` from a "previous attempt" → resume → `installed`; the final folder holds no `*.incomplete` and no `.qwartz-install.lock`, `catalog.inspect_folder(final).complete is True`, and no progress `done` exceeds `total`.
  - `test_disk_full_refuses_before_starting`: monkeypatch `shutil.disk_usage` → `error` `disk_full`, and no hf is started.
  - `test_collision_names_by_author`: `<models>/<name>` exists with another repo's record → the final folder is `<name>--<author>`.
  - `test_already_installed_errors`.
  - `test_gated_error_passes_through`: code `gated`, and the message contains `requires approval`.
  - `test_py_files_excluded`: the hf argv contains `--exclude '*.py'`.
  - `test_hf_child_env_has_progress_settings`: the fake hf dumps its env to a file; it contains `TQDM_POSITION=-1`, `HF_HUB_DISABLE_PROGRESS_BARS=0` and `HF_HUB_DISABLE_UPDATE_CHECK=1`, and no `AI_AGENT` or `CLAUDECODE`.
- [ ] **Step 3: Run them.** Expected: FAIL.
- [ ] **Step 4: Implement `hub_install.py`.**
  - At start, `os.setpgid(0, 0)`, so the app can `killpg` the helper and its hf child together.
  - **The install lock** exactly as PROTOCOL install, "The install lock": `flock` on `.qwartz-install.lock` before touching the staging folder, the pid written into it, hf started with `pass_fds=(lock_fd,)`. Liveness is the lock, never the record's pid. Put the probe and the stop rule in one function that `scan` (`pid_alive`) reuses.
  - Delete every `*.incomplete` under `.cache/huggingface/download/` (at any depth) once the lock is held and before hf starts, and again after hf exits (0 or paused).
  - A stdin-EOF watcher thread (only when `stdin`'s fd is a FIFO or socket: `stat.S_ISFIFO`/`S_ISSOCK` of `os.fstat(fd)`; not for `/dev/null`, a file, a terminal or an object without a real fd) and a SIGTERM handler both set a stop Event. On stop: terminate the hf child, wait 3 s then kill it, wait for it to exit, delete the `.incomplete` files, emit `paused`, exit 0.
  - Progress is `max(parsed stderr bytes, bytes on disk)`: on-disk bytes are files plus `.incomplete` under the staging folder, excluding `.cache` metadata files. It is emitted at most every 0.25 s.
  - Completion: after the sweep, every planned file exists at its tree size. Then the record becomes `complete`, staging is renamed to final with `os.rename`, the lock file is deleted from the final folder, and `installed` is emitted.
  - A non-zero hf exit: the last `Error: …` line of stderr becomes the error message (`gated` if it contains "Access denied", `not_found` if it contains "not found", else `download_failed`). Staging is kept so the install can resume. Exit 1.
- [ ] **Step 5: Run the tests**, then `uv run --frozen pytest -q`. Expected: all pass.
- [ ] **Step 6: Commit:** `git add worker/src/qwartz/hub_install.py worker/src/qwartz/hub.py worker/tests/test_hub_install.py worker/tests/fake_hf.py && git commit -m "hub helper: install with staging, record-first resume, pause on SIGTERM or EOF"`

### Task 6: `WorkerClient` hardening and token-clean environments

**Files:**
- Modify: `app/Qwartz/Worker/WorkerClient.swift`, `app/Qwartz/Worker/WorkerProtocol.swift`, `app/QwartzTests/WorkerClientTests.swift`

**Interfaces:**
- Produces:
  - `static func workerEnvironment(from: [String: String], token: String? = nil) -> [String: String]`. It also drops `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` and `HUGGING_FACE_API`, and sets `HF_TOKEN` when `token` is non-nil.
  - `WorkerConfiguration.token: String?`.
  - `func request(_ command: WorkerCommand, timeout: Duration?) async throws -> WorkerEvent`. Non-work commands default to 30 s; the existing `request(_:)` calls it with the default. A timeout throws `WorkerError.unexpectedReply("no reply to <cmd> within 30 s")`.
  - An undecodable line with a readable `"id"` that matches a pending request fails that request with `WorkerError.unexpectedReply("unreadable reply: <first 200 bytes>")` and runs `complete(id)`.

- [ ] **Step 1: Write the failing tests.**
  - `anUnreadableReplyFailsItsRequest`: use a stub worker script, `app/QwartzTests/Fixtures/stub_worker.py`. It replies `{"v":1,"id":"<id>","event":"models","models":[{"bad":1}]}` to `models`. The `request(.models)` call throws `unexpectedReply`, and a following work command does not throw `busy`.
  - `workerEnvironmentStripsTokens`: input with `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` and `HUGGING_FACE_API` → none survive; with `token: "t"` → `HF_TOKEN == "t"`.
  - `nonWorkRequestsTimeOut`: the stub ignores `stats` → `request(.stats, timeout: .milliseconds(300))` throws within 2 s.

  The stub is a `qwartz` package (`qwartz/__init__.py`, `qwartz/__main__.py`, standard library only) written into a temporary `workerDirectory` whose `.venv/bin/python` is a symlink to `worker/.venv/bin/python`. `-m qwartz` finds the stub first because the working directory leads `sys.path`. It answers `hello` with a valid `ready` (copy the field set from `server.py`).
- [ ] **Step 2: Run** `xcodegen generate && xcodebuild … test -only-testing:QwartzTests/WorkerClientTests`. Expected: FAIL.
- [ ] **Step 3: Implement.** In `received`, on a decode failure, decode a lenient `struct IDOnly: Decodable { var id: String? }`.
- [ ] **Step 4: Run the full app test suite.** Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -am "WorkerClient: fail requests on unreadable replies, request timeouts, token-free child environments"`

### Task 7: `HubClient`, hub event types, and the token store

**Files:**
- Create: `app/Qwartz/Hub/HubProtocol.swift`, `app/Qwartz/Hub/HubClient.swift`, `app/Qwartz/Hub/TokenStore.swift`, `app/QwartzTests/HubClientTests.swift`
- Modify: `app/Qwartz/Models/AppSettings.swift`, `app/QwartzTests/SettingsTests.swift`, `app/QwartzTests/TestSupport.swift`

**Interfaces:**
- Produces:
  - **Codable mirrors of the Task 1 shapes** (snake_case; decoded with `.convertFromSnakeCase`): `HubClassification`, `HubResult`, `HubInspection`, `HubInstalled`, `HubPaused`, `HubBuiltinImage`, `ChatModelInfo` (`key, label, repo, revision, bytes, folderName, thinking, tools, contextLimit, maxTokens, samplingThink: ChatSampling?, samplingPlain: ChatSampling, residentGb, role, custom, path, installed`), `HubScan` (`installed, paused, builtinImage, chatModels: [ChatModelInfo], chatUnusable: [UnusableModel]`), `HubPlan`, `HubPasted`, `HubWhoami`, and `ChatSampling: Codable { temperature, topP, topK, minP, presencePenalty, repetitionPenalty }`, all optional (in `Hub/HubProtocol.swift`; Task 13's `ChatParams` reuses it). `gated` is `String?` (the helper sends `"auto"`, `"manual"` or null, never a Bool), and `fit` is `String?` in both `HubResult` and `HubInspection`; the fixtures are all ungated, so add one decode test with `"gated":"manual"`.
  - `enum HubEvent { scan, result, done(count), inspection, plan, progress(done: Int64, total: Int64, bytesPerSecond: Double), installed(path: String, name: String, bytes: Int64), paused(done: Int64, total: Int64), whoami, parsed, error(code: String, message: String), unknown(String) }` with `static func decode(_ line: Data) throws -> HubEvent`.
  - `enum HubError: Error, LocalizedError { failed(code: String, message: String), exited(Int32, logTail: [String]), launchFailed(String), noReply(logTail: [String]), unreadableReply(event: String?, detail: String) }`. A stdout line the app can't decode is skipped, and the run then ends with `unreadableReply` (unless the helper sent an `error` event), so an unreadable `installed` or `paused` never passes for a clean end or a cancel.
  - `struct HubConfiguration: Sendable { workerDirectory: URL; fixtures: URL?; hfCommand: String?; token: String?; baseEnvironment: [String:String] }`.
  - `struct HubRun: Sendable { let pid: Int32; let events: AsyncThrowingStream<HubEvent, any Error>; func cancel() }`. `cancel()` sends SIGTERM to the process group, then SIGKILL after 3 s.
  - `actor HubClient`, with `init(configuration:)` and:
    - `func start(_ args: [String], input: Data? = nil) throws -> HubRun`: stdin is always a `Pipe`. With `input`, it is written and stdin closed; without, stdin stays open until the run ends (install pauses on its EOF);
    - `scan(modelsDir: URL) async throws -> HubScan`;
    - `search(query: String, kind: String, sort: String, limit: Int) async throws -> [HubResult]`;
    - `inspect(repo: String, revision: String?, include: [String], exclude: [String], modelsDir: URL) async throws -> HubInspection`;
    - `whoami() async throws -> HubWhoami`;
    - `parse(_ text: String) async throws -> HubPasted`, which sends the text as `input`, never in argv;
    - `install(repo:sha:modelsDir:name:include:exclude:) throws -> HubRun`.
  - `protocol TokenStore: Sendable { func read() -> String?; func write(_ token: String?) throws }`; `FileTokenStore(url:)`, which writes with POSIX permissions 0600 and deletes the file on nil; and `MemoryTokenStore`.
  - `AppSettings`:
    - `tokenStore: TokenStore`: `QWARTZ_TOKEN_FILE` if set, else `~/Library/Application Support/Qwartz/hf_token`;
    - `hubConfiguration() -> HubConfiguration?`: `QWARTZ_HUB_FIXTURES` → `fixtures`; `QWARTZ_HF_COMMAND` → `hfCommand`; `baseEnvironment` is `environment`.
  - The helper's environment is `WorkerClient.workerEnvironment(from: baseEnvironment, token: token)`, plus `QWARTZ_HF_COMMAND` when set.

- [ ] **Step 1: Write the failing tests** against the real helper with `--fake worker/tests/fixtures/hub` (args: `["-m","qwartz.hub","--fake",fixtures,…]` when `fixtures` is set):
  - `searchReturnsClassifiedResults`.
  - `inspectDefaultChatModel`: `sha.hasPrefix("6471ad9c")`.
  - `scanOfAnEmptyFolder`: `installed.isEmpty`; `chatModels.filter { !$0.custom }.count == 2`, both with `installed == false`.
  - `installRunsToInstalled`: uses `fake_hf.py` via `QWARTZ_HF_COMMAND`, plus a plan file with 3 files of 200 KB. Progress events arrive, `installed` comes last, and the folder exists.
  - `cancelPausesTheInstall`: `run.cancel()` after the first progress → the stream yields `paused` and finishes. The staging folder stays.
  - `helperErrorBecomesHubError`: inspecting an unknown repo throws `.failed(code: "not_found", …)`.
  - `parseSendsTheTextOnStdin`: `parse("hf download a/b --token=hf_" + 34 letters)` → `repo == "a/b"`, `ignored == ["--token=***"]`; the helper's argv holds no part of the text.
  - `tokenReachesOnlyTheHelperEnv`: `whoami` with `token: "hf_test"` → `source == "settings"`; with nil → not `"settings"`.
  - `fileTokenStoreIs0600`: `SettingsTests`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Launch like `WorkerClient`: `Process`, the venv python, `currentDirectoryURL = workerDirectory`.
  - Read stdout with the same blocking-read thread pattern: factor `WorkerClient.chunks(of:name:)` into an internal free function `pipeChunks(of:name:)` and reuse it.
  - Collect stderr lines, keeping the last 50 for error reports.
  - A non-zero exit with no `error` event → `.exited(status)`.
- [ ] **Step 4: Run the full suite.** Expected: PASS.
- [ ] **Step 5: Commit:** `git add app/Qwartz/Hub app/QwartzTests/HubClientTests.swift … && git commit -m "HubClient: run the hub helper, decode its events, token store"`

### Task 8: `ModelLibrary`, the Models screen, Settings → Hugging Face, and quitting during an install

**Files:**
- Create: `app/Qwartz/Models/ModelLibrary.swift`, `app/Qwartz/Views/ModelsView.swift`, `app/QwartzTests/ModelLibraryTests.swift`
- Modify:
  - `app/Qwartz/Models/AppModel.swift` (`AppSection` gains `.chat` and `.models`, with icons `bubble.left.and.text.bubble.right` and `shippingbox`; add `let library: ModelLibrary`);
  - `app/Qwartz/Models/JobQueue.swift` (`Job.Work.download(model: ModelInfo)`);
  - `app/Qwartz/Views/ContentView.swift`, `app/Qwartz/Views/SettingsView.swift`, `app/Qwartz/QwartzApp.swift`, `app/QwartzTests/ViewSmokeTests.swift`.

**Interfaces:**
- Consumes: `HubClient`, `TokenStore`, `AppSettings.hubConfiguration()`, `AppSettings.customModelsFolder`.
- Produces `@MainActor @Observable final class ModelLibrary`:
  - `init(settings: AppSettings, trash: @escaping (URL) throws -> Void = HistoryStore.trashItem)`;
  - search state: `var query`, `var kind: Kind (.all,.chat,.image)`, `var sort: Sort (.downloads,.likes,.updated,.trending)`, `var onlyRunnable = true`; `private(set) var results: [HubResult]`, `searching: Bool`, `searchError: String?`;
  - selection and inventory: `private(set) var selected: HubInspection?`, `inspecting: Bool`; `private(set) var scan: HubScan?`;
  - installs: `private(set) var installs: [Install]`, where `Install: Identifiable { id: UUID; repo; sha; name; state: .queued|.running(done,total,bps)|.failed(String) }`;
  - `var whoami: HubWhoami?`;
  - actions: `func search() async`; `func select(repo: String, revision: String? = nil, include: [String] = [], exclude: [String] = []) async`; `func submit(_ text: String) async`, which runs `parse` first when the text looks like a repo, URL or `hf download` line; `func refresh() async`;
  - install control: `func install(_ inspection: HubInspection)`, which queues it (one runs at a time); `func cancel(_ id: UUID)`; `func resume(_ paused: HubPaused) async` (repo, sha and name only: the helper takes the patterns from the record); `func discard(_ paused: HubPaused) async throws`, which first stops a live attempt by PROTOCOL's "The install lock" rule (non-blocking `flock` probe on `.qwartz-install.lock`, retried for 0.2 s before the pid is read from that file, `killpg` only for a group leader or a dead leader's group, never the app's own group), then trashes it; `func remove(_ item: HubInstalled) throws`, which only works when `installedByQwartz && !symlink`;
  - quitting: `var runningInstall: Install?`; `func pauseAll() async`;
  - callbacks: `var onChange: (() -> Void)?`, called after an install finishes or something is removed, so `AppModel` refreshes the image worker's `models`;
  - built-in images: `func installBuiltinChat(_ key: String) async`, which selects the pinned repo and sha, then installs; `func downloadBuiltinImage(_ key: String)`, which asks `AppModel` to enqueue `Job.Work.download` (the image worker's `download` command; progress shows in the queue).
- `JobQueue.run` handles `.download(model)`: `ensureWorker`, then `client.send(.download(DownloadParams(model: model.key)))`, with phase `.downloading`. There is no load and no result; afterwards `app.refreshModels()`.

- [ ] **Step 1: Write the failing tests** (fake helper and fixtures; `QWARTZ_MODELS_DIR` set to a temporary folder):
  - `searchFillsResultsAndHidesUnrunnable`: `onlyRunnable` hides `unsupported`, and turning it off shows them.
  - `submitPastedHfLineSelectsRepo`.
  - `installQueueRunsOneAtATime`: two installs; the second stays `.queued` until the first is installed.
  - `installThenScanListsIt`.
  - `removeRefusesSymlinksAndUserFolders`: throws for a symlink or a folder with no record.
  - `removeTrashesQwartzInstalls`: an injected `trash` closure records the URL.
  - `pauseAllPausesARunningInstall`.
  - `discardStopsALiveAttemptOnly`: a stand-in process holding the staging folder's `.qwartz-install.lock` is stopped before the injected `trash` closure gets the URL; a record `pid` of a live process that doesn't hold the lock is never signalled.
  - `ViewSmokeTests` renders `.models` with an empty and a populated library, and `.chat` with a placeholder `Text` until Task 16.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement `ModelLibrary` and `ModelsView`** after spec G "Models".
  - The view is thin and standard: a search field (Return runs `submit`), Kind and Sort pickers, the "Only what Qwartz can run" toggle, and sections for Installing, Installed (with Paused), Results, and a detail pane.
  - The detail pane shows files, total size, license, gated, Open on Hugging Face, the command in a monospaced selectable `Text` with a Copy button, and Install. A `too_big` inspection asks for confirmation; `unsupported` shows its reason with no button.
- [ ] **Step 4: Update Settings.**
  - A Hugging Face section: whoami status, a `SecureField` for the token with Save and Clear, and the caption "A token here overrides your `hf auth login`. It is stored in a private file until Qwartz is signed (Keychain then)."
  - Replace the Custom Models caption with: "Qwartz adds and removes only the folders it installed. Your own folders and links are never changed."
- [ ] **Step 5: Ask before quitting during an install.** In `AppDelegate.applicationShouldTerminate`, if `app.library.runningInstall != nil`, show an `NSAlert` with the message "An install is running (<done> of <total>). Quit and pause it?" and the buttons Quit and Cancel. Quit → `await app.library.pauseAll()`, then the existing worker stop.
- [ ] **Step 6: Run the full suite.** Expected: PASS.
- [ ] **Step 7: Commit:** `git commit -m "Models screen: search Hugging Face, install with hf download, pause, resume, remove; HF settings"`

### Task 9: Milestone 7 real check (the progress spike) and the milestone commit

Run by the main session, not a subagent. Downloads: about 8.2 GB (both defaults), as told to the user.

- [ ] **Step 1:** Run the helper the way the app does:
  `worker/.venv/bin/python -m qwartz.hub install --repo digiflow/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit --revision 6471ad9cbc5f4de34601d52380bfc0fabdfffc7f --models-dir ~/.config/qwartz/models`
  - Run it with a token-free environment (`env -u HF_TOKEN`), and log the event times.
  - At about 30%, send SIGTERM to the process group → `paused`.
  - Rerun it → it resumes and ends `installed`.
  - Record how smooth the progress was (the largest gap between changes in `done` during the 5.3 GB shard).
  - **If `done` stalls for more than 10 s while bytes are arriving**, switch the transfer to in-process `snapshot_download(local_dir=…)` with the tqdm hook from `downloads.py`, keeping the record, folder and command. Rerun Task 5's tests.
- [ ] **Step 2:** Install Phi the same way, sending SIGKILL to the helper's process group partway (a simulated crash or power loss, which leaves `hf`'s `.incomplete` behind). Then `scan` shows it under Paused with `pid_alive: false`, and Resume completes it: the installed folder holds no `*.incomplete`, and `scan` calls it usable.
  - A run by hand like Step 1's has stdin that isn't a pipe, so the helper doesn't watch it (PROTOCOL install, Pause); only SIGTERM pauses it.
- [ ] **Step 3:** `hub scan` lists both as `installed_by_qwartz`, `usable`, with `builtin` set. Then `grep -r "hf_" ~/Library/Logs/Qwartz/ || true` must find nothing token-like.
- [ ] **Step 4:** Record the timings, gaps and sizes in RECON §17 "Measured". Update CLAUDE.md: the status (M7 done), the layout (hub helper, catalog, Models screen), and the commands (`python -m qwartz.hub …`).
- [ ] **Step 5: Commit:** `git commit -am "Milestone 7: model installer with Hugging Face search"`

---

# Milestone 8: chat

### Task 10: Worker roles

**Files:**
- Modify: `worker/src/qwartz/protocol.py`, `worker/src/qwartz/server.py`, `worker/src/qwartz/__main__.py`
- Create: `worker/tests/test_roles.py`

**Interfaces:**
- Produces:
  - `ROLE_COMMANDS: dict[str, tuple[frozenset, frozenset]]` (immediate, work). The image role keeps today's sets. Chat: immediate `{"hello","stats","cancel"}`, work `{"load","unload","chat"}`.
  - `decode_request(line, role: str = "image")` and `parse_params(request, role: str = "image")`.
  - `error_event(code, message, request_id, **extra)`.
  - `ErrorCode.UNSUPPORTED="unsupported"`, `TOO_BIG="too_big"`, `CONTEXT_FULL="context_full"`.
  - `ProtocolError(..., extra: dict|None=None)`; `extra` is merged into the error event.
  - `Server(engine, input, emit, models_dir=None, role="image")`.
  - `ready` gains `role`.
  - `__main__`: `--role image|chat` (default image). `--engine` accepts `mflux|fake` for image and `mlxlm|fake` for chat; a wrong pair exits 2 with an argparse error.

- [ ] **Step 1: Write the failing tests:**
  - `test_image_ready_has_role`;
  - `test_chat_role_rejects_generate_as_unknown_command` (a `Server` with `role="chat"` and the `FakeChatEngine` stub from Task 11; until then, a minimal stub engine defined in the test);
  - `test_error_event_carries_extra_fields`;
  - `test_main_rejects_mflux_engine_for_chat_role` (subprocess, exit code 2).
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Dispatch through per-role tables; the image paths stay as they are.
- [ ] **Step 4: Run `uv run --frozen pytest -q`.** Expected: all pass (the image tests unchanged).
- [ ] **Step 5: Commit:** `git commit -am "worker: per-role command tables (image, chat)"`

### Task 11: Chat engine interface, fake chat engine, chat commands in the server

**Files:**
- Create: `worker/src/qwartz/chat_engine.py`, `worker/src/qwartz/engine_chat_fake.py`, `worker/tests/test_chat_server.py`
- Modify: `worker/src/qwartz/protocol.py` (`ChatLoadParams`, `ChatParams`, `ChatMessage`, `ToolCall`, `SamplingParams`), `worker/src/qwartz/server.py`, `worker/src/qwartz/__main__.py`, `worker/tests/conftest.py` (a `chat_worker` fixture)

**Interfaces:**
- Produces:
  - `ChatContext(JobContext)`, with:
    - `delta(channel: str, text: str)`;
    - `prompt_progress(done: int, total: int)`, which emits and checks cancel;
    - `tool_call(call_id: str, name: str, arguments: dict)`;
    - `tool_call_error(raw: str, reason: str)`;
    - `check_cancel()`, inherited.
  - `ChatResult(finish_reason: str, prompt_tokens: int, generation_tokens: int, prompt_tps: float|None, generation_tps: float|None, peak_memory: float|None)`.
  - `ChatEngine` (ABC):
    - `info() -> dict`;
    - `load(spec: ChatModelSpec, ctx: JobContext) -> dict`, which returns `{"bits": int|None}`;
    - `unload() -> None`;
    - `chat(spec, params: ChatParams, ctx: ChatContext) -> ChatResult`;
    - `memory() -> dict`;
    - `classify_error(e) -> ErrorCode|None`.
  - `FakeChatEngine(step_delay=0.02, working_set_gb=12.7)`.
  - The server's chat work:
    - **`load`:** `get_chat_model`. If `spec.resident_gb > working_set_gb` → `too_big` with the message "<label> needs about N GB; this Mac's GPU working set is M GB." Then → `loaded {model, checkpoint: spec.path, bits, lazy: false, context_limit}`.
    - **`chat`:** not loaded, or a different model → `not_loaded`. Tools given to a spec without `tools` → `unsupported`. Then → `chat_done`.
    - **`unload`** → `unloaded`. After `load`, `unload` and `chat`, emit a `stats` event (`model`, `checkpoint`, `mlx_*`).
- The fake engine's behaviour (which the Swift tests rely on):
  - **Token count** is the total number of whitespace-separated words in all messages. More than `context_limit` → `ProtocolError(CONTEXT_FULL, "This chat is longer than the model's context (N of M tokens).", extra={"prompt_tokens": N, "limit": M})`.
  - **Prefill:** two `prompt_progress` events (half, then all).
  - **Reasoning:** with `think`, `chat_delta` reasoning words "Thinking about it." first.
  - **Tool call:** if `tools` are given and the **last message is a user message** whose text contains `draw` or `image` (case-insensitive) → `tool_call {call_id: "call_<k>", name: "generate_image", arguments: {"prompt": <user text>}}`, finish `tool_calls`.
  - **`badcall`** → `tool_call_error {raw: "<tool_call>oops", reason: "No function provided."}`, finish `tool_calls`.
  - **After a tool result:** if the last message is a `tool` message → the answer "Here is what I made: <first 60 chars of its content>".
  - **Otherwise** the answer is "You said: <last user text>".
  - **Cancel:** checked per word.
  - Each word is a separate `chat_delta`, with `step_delay` between words.

- [ ] **Step 1: Write the failing tests:**
  - `test_load_then_chat_streams_answer_words`;
  - `test_think_streams_reasoning_first`;
  - `test_tool_call_ends_turn`;
  - `test_tool_result_does_not_trigger_another_call`;
  - `test_badcall_gives_tool_call_error`;
  - `test_cancel_mid_stream_gives_cancelled_chat_done`;
  - `test_cancel_during_prefill`;
  - `test_second_chat_while_busy_gets_busy`;
  - `test_context_full_has_counts`;
  - `test_too_big_refuses_load` (a custom spec with `resident_gb` 20);
  - `test_tools_to_phi_unsupported`;
  - `test_chat_before_load_not_loaded`;
  - `test_messages_validation`: a bad role, a tool message without `tool_call_id`, and `arguments` that is not an object → `bad_request`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Builder's call: whether to keep `chat_done` emission in the server, with `ChatResult` returned by the engine.
- [ ] **Step 4: Run `uv run --frozen pytest -q`.** Expected: all pass.
- [ ] **Step 5: Commit:** `git commit -m "chat worker: engine interface, fake engine, load/unload/chat commands"`

### Task 12: `MlxChatEngine` and `ChatTextRouter`

**Files:**
- Create: `worker/src/qwartz/chat_text.py`, `worker/src/qwartz/engine_mlxlm.py`, `worker/tests/test_chat_text.py`, `worker/tests/test_engine_mlxlm.py`
- Modify: `worker/src/qwartz/__main__.py` (`--engine mlxlm` → `MlxChatEngine`)

**Interfaces:**
- Produces:
  - `ChatTextRouter(start_in_reasoning: bool, tool_start: str|None, tool_end: str|None)`. `feed(text) -> list[tuple]` and `finish() -> list[tuple]` return items `("delta", channel, text)` or `("tool", raw_text)`. It holds back a partial marker at the end of a chunk. `<think>` in the answer switches to reasoning and `</think>` switches back. Tool markers inside the reasoning are plain text. After the end of a tool call, it reports `done=True` (the attribute `router.tool_complete`).
  - `MlxChatEngine(cache_dir: Path = ~/Library/Caches/qwartz/prompt-cache)`, which implements `ChatEngine`. Its pure helpers:
    - `build_template_messages(params) -> list[dict]`: `tool_calls` become `[{"type":"function","id":…,"function":{"name":…,"arguments":<object>}}]`, `reasoning_content` is passed through, and Phi gets `content=""` instead of null;
    - `make_sampling(params.sampling, spec, think) -> (sampler, logits_processors)`.

- [ ] **Step 1: Write the failing tests:**
  - `test_chat_text.py`:
    - `test_markers_split_across_chunks`: `"</thi"` then `"nk>answer"`;
    - `test_starts_in_reasoning_when_think`;
    - `test_tool_call_extracted_and_completes`;
    - `test_text_after_tool_end_is_ignored`;
    - `test_tool_marker_inside_reasoning_is_text`;
    - `test_no_markers_passthrough`.
  - `test_engine_mlxlm.py` (no weights):
    - `test_template_messages_object_arguments`;
    - `test_phi_null_content_becomes_empty`;
    - `test_sampling_uses_think_defaults` (assert on the values passed to `make_sampler`, with `make_sampler` monkeypatched);
    - `test_load_refuses_model_file_key` (a temporary folder with `config.json` holding `model_file` → `ProtocolError` `unsupported`, raised before any mlx-lm import of weights).
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
  - **Load:** `mlx_lm.load(spec.path)`, never a repo id.
  - **Prompt:** `tokenizer.apply_chat_template(msgs, tools=tools or None, add_generation_prompt=True, enable_thinking=think, tokenize=True)`. Longer than `context_limit` → `CONTEXT_FULL` with the counts.
  - **Prompt cache:** reuse only on an exact token prefix of the stored snapshot (Qwen3.5 caches can't trim). Snapshot at the end of the conversation without the generation prompt, following `mlx_lm/server.py`'s `LRUPromptCache` approach. On `unload`, `save_prompt_cache(cache_dir/<cache_key>.safetensors, …, metadata={"tokens": json})`; on the next `chat` with that key after a reload, `load_prompt_cache`. **Measure the re-prefill; if a 4k-token re-prefill takes under 2 s on the real run, delete the save and load code (spec D).**
  - **Generation:** `stream_generate(..., prompt_cache=…, prompt_progress_callback=ctx.prompt_progress)`. Feed each `resp.text` to the router; send cancel checks per token; close the generator on cancel or when the tool call completes. Parse tool text with `tokenizer.tool_parser(raw, tools)`, which returns `{"name","arguments"}`; an exception → `tool_call_error`.
  - **Memory and errors:** `memory()` as in `MfluxEngine`; `classify_error` maps memory errors to `oom`.
- [ ] **Step 4: Run `uv run --frozen pytest -q`.** Expected: all pass.
- [ ] **Step 5: Commit:** `git commit -m "chat worker: mlx-lm engine with reasoning split, tool calls and prompt cache"`

### Task 13: Swift chat protocol and a role-aware `WorkerClient`

**Files:**
- Modify: `app/Qwartz/Worker/WorkerProtocol.swift`, `app/Qwartz/Worker/WorkerClient.swift`, `app/Qwartz/Models/AppSettings.swift`
- Create: `app/QwartzTests/ChatProtocolTests.swift`, `app/QwartzTests/ChatWorkerTests.swift`

**Interfaces:**
- Produces:
  - `enum JSONValue: Sendable, Hashable { string(String), number(Double), bool(Bool), null, array([JSONValue]), object(JSONObject) }`, with `init(any:)` and `var any: Any` for `JSONSerialization`, and `jsonData()`, which writes compact JSON keeping each object's key order. `JSONObject` (review fix) keeps the order its keys were written in (a literal keeps its order; a `[String: JSONValue]` goes in sorted), has `subscript(key)`, `keys`, `entries` and `dictionary`, and compares equal whatever the order.
  - `ChatMessagePayload { role, content, reasoningContent: String?, toolCalls: [ToolCallPayload]?, toolCallId: String? }` and `ToolCallPayload { id, name, arguments: [String: JSONValue] }`.
  - (Consumes, not produced: `ChatSampling`, already defined in `Hub/HubProtocol.swift` by Task 7, with `temperature, topP, topK, minP, presencePenalty, repetitionPenalty`, all optional. Don't declare it again. Since `ChatParams` is encoded with `JSONSerialization`, write its keys in snake_case yourself: `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repetition_penalty`. A nil one may be null or left out: either takes the model's default (PROTOCOL, chat, `sampling`).)
  - `ChatParams { model, messages, tools: [JSONValue]?, think, sampling: ChatSampling?, maxTokens, contextLimit, cacheKey }` and `ChatLoadParams { model }`.
  - `WorkerCommand.loadChat(ChatLoadParams)` (wire name `"load"`, work) and `.chat(ChatParams)` (work). **Both are written with `JSONValue.jsonData()`** (explicit snake_case envelope keys; argument and schema keys untouched; tool schemas in the order they were written, which the template's `tool | tojson` keeps).
  - `WorkerEvent`: `.promptProgress(done: Int, total: Int)`, `.chatDelta(channel: String, text: String)`, `.toolCall(callId: String, name: String, arguments: [String: JSONValue])` (decoded with `JSONSerialization`), `.toolCallError(raw: String, reason: String)` and `.chatDone(ChatDone)`. Only `chatDone` is terminal.
  - `ChatDone { finishReason, promptTokens, generationTokens, promptTps: Double?, generationTps: Double?, peakMemory: Double? }`.
  - `LoadedInfo.contextLimit: Int?`, `WorkerFailure.promptTokens: Int?` and `limit: Int?`.
  - `ReadyInfo.families: [String]?` and `role: String?`, plus `mlxLm: String?`.
  - `ModelInfo.residentGb: Double?` and `peakGb: Double?`.
  - `WorkerConfiguration.Role { image, chat }` and `var role: Role = .image`; `Engine` gains `.mlxlm`. The arguments become `-m qwartz --role <role> --engine <engine> …`.
  - `AppSettings`:
    - `chatLogFile`: `QWARTZ_CHAT_LOG_FILE`, else `~/Library/Logs/Qwartz/chat-worker.log`;
    - `chatWorkerConfiguration() -> WorkerConfiguration?`: engine `.fake` when the effective engine is fake, else `.mlxlm`;
    - `workerConfiguration()` passes `token: tokenStore.read()`.

- [ ] **Step 1: Write the failing tests:**
  - `ChatProtocolTests`:
    - `toolArgumentKeysSurviveTheWire`: encode `.chat` with arguments `{"negativePrompt": 1, "top_k": 2}` and a tool schema with `additionalProperties`; the JSON line holds those exact keys. Decode a `tool_call` line whose `arguments` are `{"negativePrompt": "x"}`; the key is unchanged.
    - `chatDoneIsTerminalDeltasAreNot`;
    - `errorCarriesContextCounts`;
    - `readyWithoutFamiliesDecodes`.
  - `ChatWorkerTests` (real worker, `--role chat --engine fake`):
    - `startsAndReportsRole`;
    - `loadChatThenStream`: collect deltas in order, ending in `.chatDone(finishReason: "stop")`;
    - `toolCallRoundTrip`;
    - `cancelEndsWithCancelled`;
    - `imageAndChatWorkersRunSideBySide`: two clients, and a SIGKILL of the chat worker leaves the image worker `idle`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the full suite.** Expected: PASS (the image tests unchanged).
- [ ] **Step 5: Commit:** `git commit -m "app: chat protocol types and a role-aware WorkerClient"`

### Task 14: `ComputeArbiter`, `JobQueue` owners, and the chat worker slot in `AppModel`

**Files:**
- Create: `app/Qwartz/Models/ComputeArbiter.swift`, `app/QwartzTests/ArbiterTests.swift`
- Modify: `app/Qwartz/Models/JobQueue.swift`, `app/Qwartz/Models/AppModel.swift`, `app/Qwartz/Models/AppSettings.swift`, `app/Qwartz/Models/SystemMonitor.swift`, `app/QwartzTests/AppFlowTests.swift`

**Interfaces:**
- Produces:
  - `@MainActor final class ComputeArbiter`:
    - `enum Holder: Equatable { image(UUID), chat(UUID) }`; `private(set) var holder: Holder?`;
    - `func acquire(_ who: Holder) async throws -> Lease`. Chat waiters go before image waiters; FIFO within a kind. Cancelling the waiting task removes it and throws `CancellationError`.
    - `struct Lease { let holder: Holder; func release() }`, which releases once. The arbiter only orders; memory actions belong to the acquirer.
  - `JobQueue`:
    - `enum Owner: Equatable, Sendable { user, chat(UUID) }`; `Job.owner: Owner = .user`;
    - `enum Outcome: Equatable { finished(Result.ID, URL), failed(String), cancelled, dropped }`;
    - `func enqueue(_ jobs: [Job], completion: ((Job.ID, Outcome) -> Void)? = nil)`. The completion is called exactly once per job.
    - `func cancel(owner: Owner)`;
    - chat-owned results are recorded through `onFinished` (History) but **not** inserted into `results` and never selected;
    - `run` acquires `.image(job.id)` before `ensureWorker`, calls `app.prepareForImage(job)`, and releases in `defer`. `.download` jobs don't take the lease.
  - `AppSettings`:
    - `chatMemoryRule: ChatMemoryRule (.free, .keepWhenFits)`, key `"chatMemoryRule"`, default `.free`;
    - `chatImageModel: String`, key `"chatImageModel"`, defaulting to `defaultGenerateModel`.
  - `AppModel`:
    - `let arbiter = ComputeArbiter()`;
    - chat worker state: `private(set) var chatClient: WorkerClient?`, `chatWorkerState: WorkerState`, `chatLoaded: ChatLoaded? (key, path, bits, contextLimit, residentGb)`, `chatStats: WorkerStats?`, `chatLogTail: [String]`, `chatLastActivity: Date`;
    - lifecycle: `func startChatWorker() async`, `stopChatWorker() async`, `restartChatWorker() async`, and `func ensureChatWorker() async throws -> WorkerClient` (a crashed chat worker throws; `ChatModel` decides on the one automatic restart);
    - `func ensureChatLoaded(_ model: ChatModelInfo) async throws`;
    - `func unloadChat(timeout: Duration = .seconds(10)) async`: on timeout or error, SIGKILL the chat worker and wait for its exit;
    - `func prepareForImage(_ job: JobQueue.Job) async`: when `chatLoaded != nil` and (`settings.chatMemoryRule == .free` or `(job.model.peakGb ?? 15) + chatLoaded.residentGb > budgetGB`) → `await unloadChat()`;
    - `func prepareForChat(_ model: ChatModelInfo) async`: when `loaded != nil && workerState == .idle` and `(model(loaded.key)?.residentGb ?? 10) + model.residentGb > budgetGB` → unload the image model through a new `unloadForChat()`, which bypasses `canUnload` but requires `arbiter.holder` to be `.chat`. It sets `statusNote = "Unloaded <label> to make room for <chat label>."`;
    - `var budgetGB: Double`: `ready?.gpuWorkingSetGb ?? settings.physicalMemoryGB * 0.75`;
    - idle unload covers the chat model too, with its own clock;
    - `stopWorker()` and a worker exit still drop every queued image job, chat-owned ones included; each dropped job's completion gets `.dropped`. The chat worker's exit or errors never touch `JobQueue`.
  - `SystemSampler.sample(workerPID:chatPID:)` → `SystemSnapshot.chatFootprint: UInt64?`.
  - Tests: once `AppModel` builds the chat worker from `settings.chatWorkerConfiguration()`, every test `AppSettings` environment that sets `QWARTZ_LOG_FILE` (AppFlowTests, HandCheckTests) also sets `QWARTZ_CHAT_LOG_FILE` to a temporary file. Otherwise `WorkerLog` creates `~/Library/Logs/Qwartz/chat-worker.log` (Task 13 review).

- [ ] **Step 1: Write the failing tests:**
  - `ArbiterTests` (pure, no workers):
    - `oneHolderAtATime`;
    - `chatGoesBeforeQueuedImages`;
    - `fifoWithinKind`;
    - `cancelledWaiterIsRemoved`;
    - `agentImageDoesNotWaitOnItsOwnTurn`: the chat holds the lease, releases it, then enqueues an image → the image acquires it.
  - `AppFlowTests` (fake image and chat workers):
    - `imageJobUnloadsTheChatModelFirst` (rule `.free`): `chatLoaded` becomes nil before the job's first `progress`;
    - `keepWhenFitsKeepsChatForZImage`;
    - `chatLoadUnloadsQwenWhileJobsQueued`: a fake `ModelInfo` with `residentGb` 10; the image `loaded` becomes nil and `statusNote` is set;
    - `unloadTimeoutKillsChatWorkerAndJobRuns`: the chat worker runs with `--fake-step-delay 5`, so `unload` can't be answered while a chat runs; use `unloadChat(timeout: .milliseconds(500))`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the full suite.** Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -m "app: one GPU lease, job owners, chat worker slot, memory rule"`

### Task 15: `ChatStore`, `ChatModel` (the agent loop) and `ImageTool`; History `source`

**Files:**
- Create: `app/Qwartz/Models/ChatStore.swift`, `app/Qwartz/Models/ChatModel.swift`, `app/Qwartz/Models/ImageTool.swift`, `app/QwartzTests/ChatModelTests.swift`
- Modify: `app/Qwartz/Models/History.swift` (`HistoryItem.source: String?`, recorded from `Job.owner`), `app/Qwartz/Models/AppModel.swift` (`let chat: ChatModel`), `app/QwartzTests/HistoryTests.swift`

**Interfaces:**
- Produces:
  - SwiftData:
    - `@Model ChatThread { id: UUID, title: String, created: Date, updated: Date, modelKey: String, think: Bool, imageTool: Bool, systemPrompt: String, @Relationship(deleteRule: .cascade) messages: [ChatMessage] }`;
    - `@Model ChatMessage { id: UUID, order: Int, created: Date, role: String, text: String, reasoning: String?, reasoningSeconds: Double?, toolCallsJSON: Data?, toolCallID: String?, imagePaths: [String], statsJSON: Data?, error: String?, turnID: UUID? }`;
    - `ChatStore(container:)`, with `.forApp(environment:)` (`~/Library/Application Support/Qwartz/Chats.store`, in memory when `QWARTZ_HISTORY_IN_MEMORY=1`) and `.inMemory()`.
  - `ImageTool`:
    - `static let schema: JSONValue`, exactly:
      `{"type":"function","function":{"name":"generate_image","description":"Make an image on the user's Mac with the local image model. Returns the saved file names.","parameters":{"type":"object","properties":{"prompt":{"type":"string","description":"A vivid, detailed description of the image."},"width":{"type":"integer","description":"Width in pixels (default 1024)."},"height":{"type":"integer","description":"Height in pixels (default 1024)."},"seed":{"type":"integer","description":"A seed to repeat a result."},"count":{"type":"integer","description":"How many images, 1 to 4 (default 1)."}},"required":["prompt"]}}}`;
    - `struct ToolArgumentError: Error { let message: String }`: for example "width must be a number", or "prompt is empty".
    - `static func jobs(arguments: [String: JSONValue], model: ModelInfo, lowRam: Bool, outputFolder: URL, taken: Set<String>, owner: JobQueue.Owner, now: Date = .now) -> Result<[JobQueue.Job], ToolArgumentError>`. The size defaults to 1024; values are snapped with `GenerateModel.snap(_, multiple:, min:, max:)`; count is clamped to 1…4; the seed is random unless given; steps and guidance are nil; names come from `OutputNaming.nextURL`.
    - `static func resultText(_ outcomes: …) -> String`: compact JSON, `{"ok":true,"model":…,"images":[{"file":…,"width":…,"height":…,"seed":…}],"seconds":…}` or `{"ok":false,"error":…}`.
  - `ChatModel` (`@MainActor @Observable`):
    - `init(app: AppModel, store: ChatStore)`;
    - chats: `var chats: [ChatThread]`, `var selectedID: UUID?`;
    - turn state: `private(set) var turn: TurnState?`, where `TurnState { chatID, phase: .waitingForGPU|.startingWorker|.loadingModel|.prefill(done,total)|.thinking|.answering|.makingImages(done,total)|.waitingForImage, startedAt }`; `private(set) var lastStats: ChatDone?`;
    - actions: `func newChat(modelKey: String?) -> ChatThread`, `func send(_ text: String, in chat: ChatThread) async`, `func stop(_ chat: ChatThread)`, `func retry(_ chat: ChatThread) async`, `func switchModel(_ chat: ChatThread, to key: String)`;
    - `var chatModels: [ChatModelInfo]`: `app.library.scan?.chatModels.filter(\.installed) ?? []`;
    - `static func payload(for model: ChatModelInfo, thread: ChatThread) -> [ChatMessagePayload]`. It follows spec D "Messages": reasoning only for the assistant turns after the last user message; tool turns folded into the text "Made an image: <prompt> (<file>)" when `!model.tools`; the system prompt first when non-empty.
    - `static let defaultSystemPrompt = "You are running locally in Qwartz, an image-generation app on the user's Mac. You can make images with the generate_image tool: write a vivid, detailed prompt (subject, setting, lighting, style, composition). After the tool returns, describe what you made from its result; you can't see the image itself. Answer other questions directly."`
- The loop, which is spec F:
  1. Acquire `.chat(turnID)`.
  2. `prepareForChat`, then `ensureChatWorker`. A crash triggers one automatic restart per user message, tracked on the turn.
  3. `ensureChatLoaded`, then send `.chat`. Deltas go to the assistant message; tool calls and errors are collected; `chatDone` ends the stream.
  4. **Release the lease.**
  5. If `finishReason == "tool_calls"`, for each call:
     - the count reaches 4 → the result is the limit text;
     - `tool_call_error` → the result is the "Couldn't read that tool call (…)" text;
     - the image model isn't cached → `{"ok":false,"error":"<label> isn't downloaded yet. Ask the user to download it (<size>)."}`, and the card offers Download (an alert, then `library.downloadBuiltinImage`);
     - otherwise, enqueue the jobs with owner `.chat(chat.id)` and await the completions.

     Append the `tool` messages, then loop to step 1.
  6. `context_full` → drop the oldest non-system messages, as a fraction `1 - 0.75*limit/promptTokens` of their summed text length, keeping the last user message. Insert a system-styled note message ("Older messages were left out to fit."). Retry once.
  7. Stop → cancel the chat request and `queue.cancel(owner:)`, and don't continue.

- [ ] **Step 1: Write the failing tests** (`ChatModelTests`, fake image and chat workers, an in-memory store, the library scan stubbed with a fake installed chat model with `tools: true`):
  - `plainTurnStreamsAndSaves`;
  - `drawRequestMakesAnImageThenAnswers`: a tool card, an image file present, a History row with `source == "chat"`, the final assistant text starting "Here is what I made", and Generate's `results` unchanged;
  - `fourCallLimit`;
  - `badcallBecomesToolResult`;
  - `stopCancelsReplyAndQueuedImages`;
  - `chatWorkerCrashRestartsOnceThenBanners`;
  - `chatWorkerCrashLeavesImageQueueIntact`;
  - `contextFullDropsOldTurnsAndRetries`;
  - `notDownloadedImageModelAsksInsteadOfDownloading`;
  - `phiTranscriptFoldsToolTurns`, which tests `payload`;
  - `reasoningOnlyForCurrentToolLoop`.
  - `HistoryTests.sourceIsRecorded`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the full suite.** Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -m "chat: agent loop with the generate_image tool, saved chats, History source"`

### Task 16: The Chat screen, Settings → Chat, and both workers in the banner, status bar and menu

**Files:**
- Create: `app/Qwartz/Views/ChatView.swift`
- Modify: `app/Qwartz/Views/ContentView.swift`, `app/Qwartz/Views/SettingsView.swift`, `app/Qwartz/Views/WorkerLogView.swift` (a `role` parameter and a second window id, `chat-worker-log`), `app/Qwartz/QwartzApp.swift`, `app/QwartzTests/ViewSmokeTests.swift`

- [ ] **Step 1: Write the failing smoke tests:**
  - render `.chat` with: no chat models installed (the two Install buttons visible by accessibility label), a chat with reasoning, an image card and an error, and an active turn;
  - render Settings with the Chat section;
  - the status bar with both workers (text "Chat" present).
- [ ] **Step 2: Implement** after spec G "Chat".
  - **Chat list:** `List` with New Chat.
  - **Header:** model picker, Think toggle (hidden when `!thinking`), Image tool toggle (disabled for models without tools, with help "Phi can't use tools"), and a ⚙ popover (system prompt, temperature, top_p, max reply, context cap).
  - **Transcript:**
    - in a `ScrollViewReader` that sticks to the bottom while streaming;
    - assistant text through `AttributedString(markdown:, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))`, with fenced code blocks in monospaced text;
    - reasoning in a `DisclosureGroup("Thought for N s")`, expanded while it streams;
    - tool cards with thumbnails (click opens; context menu: Reveal in Finder, Reuse Settings);
    - inline errors with Retry.
  - **Composer:** a `TextEditor`. Return sends, Shift-Return inserts a new line (an `.onKeyPress` handler). The Send button becomes Stop while a turn is active.
  - **Footer:** tok/s, context used / cap, chat memory, and the turn phase text.
  - **Startup:** `.task` starts the chat worker when `autostartAllowed`.
- [ ] **Step 3: Update the shared UI.**
  - **Settings → Chat:** "Images from chat use" (downloaded or installed image models) and "Chat model memory during image jobs" (Free it / Keep it when both fit).
  - **WorkerBanner:** add the chat crash case, with Show Chat Log and Restart Chat Worker.
  - **StatusBar:** two state dots (Image and Chat), each with its model and memory.
  - **Worker menu:** Restart Chat Worker, Unload Chat Model, Show Chat Worker Log.
  - **`applicationShouldTerminate`:** stop both workers.
- [ ] **Step 4: Run the full suite.** Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -m "Chat screen, chat settings, both workers in banner, status bar and menu"`

### Task 17: Milestone 8 real run and the milestone commit

Run by the main session, with the models from Task 9 and no further downloads. Record every item in RECON §17 "Measured".

- [ ] **Step 1:** Run each model through the chat worker with `scripts/worker-repl.py`, or a small driver script in the scratchpad that speaks the protocol. Record the load time, prefill tok/s and generation tok/s on a 1k-token prompt.
- [ ] **Step 2: Agent eval.** Send 10 varied image requests with think on, tools set to `[ImageTool.schema]` and the default system prompt. Count valid `generate_image` calls. The bar is ≥ 9/10.
  - Below the bar: add the lenient parser (JSON arguments, or the template's JSON fallback form) and one system-prompt example, then measure again.
  - Still below: stop and ask the user (spec F).
- [ ] **Step 3: The memory rule in the app.** Launch the Debug app, run a chat turn with the big model, then ask it to draw. In `worker.log` and `chat-worker.log`, the chat `unloaded` comes before the image job's first `progress`. The chat worker's `phys_footprint` is under 1 GB at that point (read it from the status bar or with `footprint <pid>`). The chat model reloads on the continuation.
- [ ] **Step 4:** Qwen-Image-2.1 Turbo selected as "Images from chat use", plus the big chat model: the chat load unloads Qwen (status note), no process is killed, and swap is noted.
- [ ] **Step 5:** A greedy continuation (temp 0) after unload and reload, with the prompt cache restored, equals one without the unload. Then decide whether to keep the cache file (Task 12, step 3).
- [ ] **Step 6:** SIGKILL each worker during the other's work → the other carries on. Then `grep -rE "hf_[A-Za-z0-9]{6,}" ~/Library/Logs/Qwartz` finds nothing.
- [ ] **Step 6b: The composer's keys, by hand** (SwiftUI takes key presses only in an active key window, so the tests can't press them): Return sends; Shift-Return adds a line; Return while composing Japanese text (an input method's marked text) confirms the conversion and does not send.
- [ ] **Step 7:** Update CLAUDE.md (the status: M7 and M8 done; the layout; the commands; the override of the brief's "one model in memory" rule). Then **commit:** `git commit -am "Milestone 8: chat with an image tool, second worker, one GPU lease"`

### Task 18: Whole-branch review

- [ ] Review every commit since `9ab1659` across correctness, concurrency and races, memory and process lifecycle, security (token and paths), protocol conformance (PROTOCOL.md against the Python against the Swift), and the spec's anti-goals.
- [ ] Verify each finding adversarially, fix the confirmed ones test-first, run both suites, and commit "Fixes from the M7–M8 review".
