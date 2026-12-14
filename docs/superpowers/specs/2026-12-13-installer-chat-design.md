# Milestones 7 and 8: model installer with Hugging Face search, then Chat with an image tool

Status: approved 2026-12-13 ("OK. build it"), after a three-reviewer builder check. Implementation plan:
`docs/superpowers/plans/2026-12-13-installer-chat.md`. The recon facts go into RECON §17 as the first step of the build
(§16 already exists).

What the user said (quoted, since it settles scope):
- "build a system to let the user install these by using huggingface-cli, and just putting them into the models
  folder, the interface has to respect the power user while still being easy, maybe you might need to build a
  menu that searches hugging face". This comes **before** the chat.
- "build a chat inside the app, and use a mlx model ... please strictly use these 2 models by default, we want
  both speed and reliability": `digiflow/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit` (quality) and
  `tbhrc/phi_3_5_mini_instruct_4bit` (speed).
- Asked what the first chat should do, the user picked **chat plus an image tool**: the big model can make images
  itself.
- On where the chat model runs: "Something that allows me to free up the model's ram while the image generation
  model runs, obviously, make that happen". The how is left to us.
- A fine-grained token in `.env` (key `HUGGING_FACE_API`) is for development runs. It is gitignored.

Calls made in this document (not the user's) are marked **(call)**.

## Why

"A harness is useless without agents." Qwartz becomes a place where a local model talks with the user and makes
images itself, not just a form for image jobs. The installer comes first because the chat models have to get onto
the disk, and the user wants that done the standard way (`hf download`, a plain folder), with a search menu.

## Goals, non-goals, anti-goals

Goals:
1. **Models screen.** Search Hugging Face and see, for each result, whether Qwartz can run it and whether it fits
   this Mac. Install it into the models folder with `hf download`, with progress, cancel and resume. Remove what
   Qwartz installed. For power users: the exact command is shown and copyable; a repo id, a Hugging Face URL or a
   whole `hf download ...` line pasted into the search field goes straight to that repo; installed folders are
   plain `hf download --local-dir` output; dropping your own folder in still works.
2. **Chat screen.** Streaming chat with a local MLX model through `mlx-lm`, the two models above as defaults,
   a thinking switch, chats saved across launches.
3. **Agent.** The big model can call one tool, `generate_image`. The job goes through the normal queue, and the
   picture appears in the chat and in History.
4. **Memory.** The chat model's memory is freed while any image job runs, and the chat model comes back by itself
   on the next turn.

Non-goals: more tools (edit, upscale, web), image input to the chat (the Qwen checkpoint ships a vision tower,
but `mlx-lm` drops it), LoRA, converting or quantizing non-MLX models, GGUF, moving the built-in image models out
of the Hugging Face cache, several chats generating at once, packaging (M6, still waiting for the user), Keychain
storage (it needs the M6 signing; see Token).

Anti-goals (a failure even if everything else works):
- Qwartz changes or deletes a folder it didn't install. Your own folders and symlinks are never touched.
- A half-downloaded model shows up as usable. This covers your own `hf download` folders too, not only Qwartz's
  installs.
- The token appears in argv, a log, the repo, a test fixture or a crash report.
- An image job runs while the chat model still holds its memory, unless the user turned that rule off **and**
  both fit.
- Chat and image generation run on the GPU at the same time.
- The agent makes images in an unbounded loop, or starts a weights download without asking.
- A crash in the chat worker takes image generation down, or the other way round. A chat-side error never drops
  the image queue.
- A worker message the app doesn't understand hangs a screen or the queue.

## Constraints (verified in recon; RECON §17 will hold them with sources)

- **Memory, 16 GB Mac.** The recommended working set is 12.7 GB. Measured: Qwen-Image q4 holds about 10 GB between
  jobs and peaks at 14 to 15 GB; Z-Image q4 holds 2.3 GB and peaks at 6.6 GB. Swap already sits at 5.9 of 7.2 GB
  with the user's apps open.
- **Big chat model** (digiflow, sha `6471ad9cbc5f4de34601d52380bfc0fabdfffc7f`, Apache-2.0, not gated): a 5.98 GB
  download and about 5.04 GB of weights in memory (the 0.91 GB vision tower is dropped). The KV cache is 32 KiB
  per token, plus a fixed 49 MiB of linear-attention state. Its prompt cache **can't be trimmed** (`ArraysCache`).
  - **Thinking** is on by default: the prompt ends in `<think>\n`, so the output starts inside the reasoning.
  - **Tools:** native tool calls use the `qwen3_coder` XML format. The template renders `tools` at the very top
    of the system turn.
  - **Past turns:** it keeps `reasoning_content` only for assistant turns after the last user message (the tool
    loop). It renders past tool calls in the trained form only when `arguments` is an object. It silently drops
    any system message after the first two.
  - **Sampling:** the model has no defaults of its own. Upstream Qwen3.5 recommends, for thinking, temp 1.0,
    top_p 0.95, top_k 20 and presence 1.5, and otherwise temp 0.7, top_p 0.8, top_k 20 and presence 1.5.
- **Small chat model** (tbhrc, sha `ba906a71b6d19447f5fc3c9bfcf115ba2e0f6fe6`, MIT, not gated): 2.15 GB, a
  byte-for-byte copy of `mlx-community/Phi-3.5-mini-instruct-4bit`, MLX-quantized.
  - Its KV cache is 384 KiB per token (1.5 GiB at 4k).
  - It has no tool calls and no thinking.
  - Its template drops the `tool` role and empty system messages, and fails on a null assistant `content`.
  - It ships `.py` files that `mlx-lm` never runs.
- **`mlx-lm` 0.32.2.** `uv add` resolves it with mlx 0.32.5, mflux 0.24.0 and transformers 5.24.1 unchanged.
  - **Process-wide side effects:** it imports transformers; at import it lowers `RLIMIT_NOFILE` to (2048, 4096)
    for good; `stream_generate` raises the wired limit to the working set while it runs; and sampling uses the
    global `mx.random`.
  - **Available APIs:** `save_prompt_cache` and `load_prompt_cache`; `make_logits_processors` with presence and
    repetition penalties; and `tokenizer.tool_parser`.
- **`huggingface-cli` is a stub** in huggingface_hub 1.33 that exits 1; `hf` replaced it. There are two `hf`
  installs: the worker venv's 1.33.0, and pipx 2.6.0 on the user's PATH. A GUI app has no PATH, and the venv's
  console script has an absolute shebang, so we run `python -m huggingface_hub.cli.hf`.
- **`hf download --local-dir`:**
  - **Layout:** it writes real files plus `.cache/huggingface/{download/*.metadata, trees/<sha>.json}`. The
    metadata holds the commit, etag and time, **not the repo id**.
  - **Resume** is per file: an unfinished file starts over.
  - **Pinned** to a full sha, it writes nothing into the HF cache. Unpinned, it leaves `refs/main` stubs, and
    the user already has some.
  - **Output:** `--format json` prints `{"path": ...}`. Progress goes to stderr through tqdm, and the byte bars
    appear only with `TQDM_POSITION=-1` when stderr isn't a TTY. Every error exits 1 with `Error: ...`.
- **HF search API.** `filter=mlx` also lets through GGUF repos tagged mlx. `library_name` is unreliable (some MLX
  Qwen3.5 repos say `transformers`). `pipeline_tag=text-generation` hides Qwen3.5 repos, which are tagged
  `image-text-to-text`. `expand[]=usedStorage` returns 400 in list calls. The tree API gives exact file sizes in
  about 0.2 s.
- **Token.** The user is logged in with `hf auth login` (a token file that refreshes until 2027-01-09).
  - huggingface_hub reads `HF_TOKEN` before the token file and never reads `HUGGING_FACE_API`.
  - `--token` would show in `ps`.
  - Builds are ad hoc signed, so a Keychain item would prompt after every rebuild, and a hosted test reading it
    would block.
- **Existing code** (confirmed by the builder check, with file:line in the review notes):
  - **The image worker** is one process with one model and one job. Its command tables are module-global
    (`protocol.py:19-23`). `Server` and `Engine` are image-shaped: `ready.families`, the work dispatch, `stats`,
    and `JobContext.step` emitting image `progress`. `ModelSpec` has no memory figures.
  - **The Swift side assumes one worker.**
    - `WorkerClient` hard-codes `-m qwartz --engine mflux|fake`, and `ReadyInfo.families` is required.
    - A line that can't be decoded is dropped even when it answers a pending request, so the request never ends
      and a work command leaves `activeWork` set, after which every work command gets `busy`. `request` has no
      timeout.
    - `workerEnvironment` passes the whole app environment on, including any inherited `HF_TOKEN`.
  - **`AppModel`** has one client, state, stats, log and idle clock. `AppModel.unload()` silently does nothing
    while the queue has work.
  - **`JobQueue`:**
    - it has a single `onFinished`, and a finished job takes over Generate's result strip;
    - it drops the whole queue on any `WorkerError.exited`;
    - it can't report results per job or cancel one owner's jobs;
    - Quit stops only the image worker.
  - **`scan_custom`:**
    - it calls any folder it can't place Unusable, so the two chat models would show up as "Can't tell which
      model this is based on";
    - it accepts a folder with one `.safetensors` per component, so a half-done `hf download` already shows as
      usable;
    - `_identify` reads `qwartz.toml` and `mflux_model.json` before names, so it needs a folder.
  - **Settings** promises "It never changes anything in this folder" (`SettingsView.swift:72`), and the M4-M5
    spec lists writing into the folder as an anti-goal. The user's request replaces both (see Installer).
  - **The image-job paths:** Generate asks before downloading (`GenerateView.swift:68-131`); `ensureLoaded`
    downloads silently.

## Approaches considered

**Where the chat model runs**
1. **A separate chat worker process (chosen).** The user's answer leaves the how to us, and this approach gives
   crash isolation. `mlx-lm`'s process-wide side effects (wired limit, rlimit, global RNG) stay out of the image
   worker. Freeing memory becomes one `unload` sent from the app. When both fit (Z-Image plus either chat model),
   both can stay loaded between jobs. It costs app plumbing: a second `WorkerClient`, a second log, stats for
   both, and a per-role server.
2. The same worker, one model at a time. This is the simplest memory story. But the engine and protocol are
   image-shaped, every switch reloads, and the agent loop would reload twice per image anyway, at the same cost
   as (1) and without the isolation.
3. The same process with two model slots. This keeps both resident, which is the opposite of what the user asked
   for, and `mlx-lm` would wire the image model's memory too. Rejected.

**How installs run**
1. **A one-shot helper process owned by the app, running the venv's `hf download` (chosen).** This is literally
   what the user asked for. The result is identical to the user's own `hf download`, and the command we show is
   the command that runs. It is independent of both workers: an image job running out of memory doesn't kill an
   install, and a 6 GB install doesn't block image jobs.
2. Extending the image worker's `downloads.py` child to local folders. That gives exact byte progress through the
   existing tqdm hook, but it's a work command in the image worker, so it blocks generation for the whole
   download, and it isn't the CLI. (It stays the fallback for the transfer alone; see Installer.)
3. Downloading over HTTP in Swift. Reimplements resume, xet and auth. Rejected.

**Where search, classification and the model lists live**
1. **The same Python helper, as one-shot `scan`, `search` and `inspect` commands (chosen).** There is one
   classifier, in Python next to `registry.py`, so "can Qwartz run this" is answered by the same code that later
   loads it. The Models screen and the Chat screen's model list work whether or not either worker is up, so the
   chat worker can start lazily. Each call costs about 0.5 s to start Python, plus the network.
2. Search in Swift with `URLSession`. Faster, but it needs a second classifier that would drift from the worker's.
3. Commands in the workers. That couples the Models screen to the workers' health, and would start the chat
   worker just to list folders.

## Design

### A. Hub helper (`worker/src/qwartz/hub.py`, `python -m qwartz.hub ...`)

A one-shot CLI in the worker package. It writes JSON Lines to stdout (documented in PROTOCOL.md as a new "Hub
helper" section, written first), logs to stderr, and exits 0 on success or 1 with an `error` line. The app
launches it the way it launches the worker: the venv's python directly, never a shell. The environment rule is in
Token. The helper never logs its environment or any header.

- **`scan --models-dir D`** reports everything installed, with no network and no mlx/mflux import:
  - image and chat folders, each with its kind, size, source repo when known, `installed_by_qwartz`, symlink or
    not, and either usable or the problem;
  - paused installs (`.installing-*`);
  - the built-in image models' cache state (the existing manifests, `downloads.is_complete`);
  - the built-in chat models' installed state.

  It feeds the Models screen and the Chat screen's model list.
- **`search --query Q [--kind chat|image|any] [--sort downloads|likes|updated|trending] [--limit N]`:**
  - calls `HfApi.list_models(search=Q, filter="mlx", sort=..., limit=..., expand=[downloads, likes,
    lastModified, library_name, pipeline_tag, tags, gated, safetensors, config])`;
  - emits one `result` per repo with a **preliminary** classification, then `done`;
  - uses no pipeline filter (it hides Qwen3.5); mflux repos are tagged `mlx`, so one call covers both kinds.
- **`inspect --repo R [--revision REV] [--include P]... [--exclude P]...`** makes one tree call
  (`/api/models/R/tree/<rev>?recursive=true`, which gives exact sizes and paginates) and fetches `config.json`,
  plus `model.safetensors.index.json` when present (small files only). It emits one `inspection` line with:
  - the **definitive** classification and the full commit sha;
  - the files to download, after the patterns, and their total size;
  - the folder name it would install to and the memory-fit label;
  - the license and gating;
  - the exact command.
- **`install --repo R --revision SHA --dest MODELS_DIR [--name NAME] [--include P]... [--exclude P]...`:** see
  Installer.
- **`whoami`** returns `HfApi.whoami()` as `{"user": ..., "source": "settings"|"login"|"none"}`. It never prints
  the token.
- **Fake mode for tests:**
  - `--fake FIXTURES_DIR` answers `search`, `inspect` and `whoami` from recorded or synthetic JSON. Fixtures
    never hold a real name, email or token; the `whoami` fixture is synthetic.
  - `install` gets a fake `hf` through `QWARTZ_HF_COMMAND`, a script that writes files slowly and honours
    SIGTERM.

**Pasted input (call):**
- A repo id or a `https://huggingface.co/<repo>` URL selects that repo.
- An `hf download ...` line is parsed for the repo, `--revision`, `--include` and `--exclude`, and those are
  honoured.
- `--local-dir` is ignored, with a note: "Qwartz installs into the models folder". Any other flag is ignored
  with the same kind of note.
- The command shown afterwards is the one Qwartz will run.

**Classification** lives in `qwartz/catalog.py`: pure functions, no mlx or mflux import, shared with the folder
scan in C. The name-only part of `registry._identify` is split out so it can run on a repo name. First match wins:
1. Any `*.gguf` file, a `gguf` field, or library gguf/ggml → **can't run**: "GGUF needs llama.cpp; Qwartz runs
   MLX models."
2. Library `mflux`, or mflux's component layout (`transformer/`, `vae/`, `text_encoder/` with an index carrying
   `mflux_version` or `quantization_level`) → an **image model**. The base comes from the name-only aliases. If
   none matches → "Image model Qwartz can't identify; after install add a `qwartz.toml` with `base = ...`"
   (installable, flagged).
   - **Built-in image repos** (e.g. `mflux-community/z-image-turbo-mflux-q4`) are offered as "Built-in: download
     to the Hugging Face cache". This uses the image worker's existing `download` command, which, as today, waits
     its turn in the image queue, instead of a second copy in the models folder **(call)**.
3. `config.json` has a `model_type` that `mlx-lm` 0.32.2 implements (through its `MODEL_REMAPPING`; the list is
   read from the installed package without importing mlx) and the weights are `model*.safetensors`:
   - top-level `"quantization"` (MLX-quantized) → a **chat model**, with its bits;
   - `quantization_config.quant_method` in awq, gptq, compressed-tensors, mxfp4 or fp8 → **chat model,
     converted at load** (mlx-lm converts these; flagged "converted at load, untested in Qwartz");
   - bitsandbytes or an unknown method → **can't run**: "bitsandbytes is CUDA-only";
   - plain bf16 or fp16 → a **chat model, unquantized**, whose size usually says "too big".
   A `vision_tower` or `*ForConditionalGeneration` marks a VLM whose vision part is unused (a note, not a block).
4. A `model_type` that mlx-lm doesn't implement → **can't run**: "mlx-lm 0.32.2 doesn't support model type X".
5. `.bin` or `.pth` only → **can't run**: "PyTorch-only weights."

From search, results the metadata can't settle are labelled "check" and resolved by `inspect` when the user
selects them.

**Memory figures and the fit label (call):**
- `ModelSpec` gains `resident_gb` and `peak_gb`. For the built-in image models they come from RECON §8; for
  chat models they are weights plus context at the cap.
- The fit label compares weights with this Mac's RAM:
  - for a chat model: `fits` up to 50% of RAM, `tight` up to the working set, `too big` beyond it;
  - for an image model: its peak against the working set.
- A "too big" model installs after a confirmation. On this Mac its **load is refused**, with the reason, rather
  than swap-storming.

### B. Installer

- **Where:** the existing models folder (`~/.config/qwartz/models`, or under `$XDG_CONFIG_HOME`). The installed
  folder is named after the repo, e.g. `.../models/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit`. If that name
  is taken by another repo, it becomes `<name>--<author>`.
- **What runs:**
  `<venv>/bin/python -m huggingface_hub.cli.hf download R --revision <full sha> --local-dir <models>/.installing-<name> [--include ...] [--exclude ...] --exclude "*.py" --format json`.
  - **Environment:** `TQDM_POSITION=-1`, `HF_HUB_DISABLE_PROGRESS_BARS=0` and `HF_HUB_DISABLE_UPDATE_CHECK=1`
    are set; `AI_AGENT` and `CLAUDECODE` are stripped.
  - **Pinned** to the sha, so nothing lands in the HF cache.
  - **`.py` is excluded** because it is never executed (mlx-lm doesn't use `trust_remote_code`).
  - **The command shown** to the user is the same line with the final folder in place of the staging folder.
  - The helper runs `hf` as its child, in its own process group.
- **An install record is written at the start (call).** Before `hf` runs, the helper writes `.qwartz-install.json`
  into the staging folder: `status: "installing"`, repo, sha, patterns, kind, base, the expected file list with
  sizes, and the helper's pid. When everything is present at its tree size, the record becomes
  `status: "complete"` with the date. The staging folder is renamed to the final name, and the helper emits
  `done`. The folder scans skip hidden entries, so a staging folder is never listed as a model.
- **Progress:**
  - the helper parses `hf`'s tqdm byte lines from stderr and polls the bytes on disk in the staging folder
    (finished files plus `*.incomplete`);
  - it reports the larger, at most every 0.25 s, as `{"event":"progress","done":n,"total":m,"bytes_per_s":...}`;
  - **the first real install, the big default, doubles as the spike.** If progress doesn't move smoothly through
    its 5.3 GB xet shard, the transfer switches to in-process `snapshot_download(local_dir=...)` with the tqdm
    hook `downloads.py` already uses. The record, the folder and the displayed command stay the same.
- **Cancel or pause:**
  - the app sends SIGTERM to the helper's process group, then SIGKILL after 3 s;
  - the helper deletes the attempt's `*.incomplete` files and keeps finished files, so Resume only fetches what's
    missing;
  - leftover `.installing-*` folders show as "Paused installs" with **Resume** (from the record) and **Discard**,
    which moves the folder to the Trash.
- **Quitting or crashing:**
  - quitting during an install asks: "An install is running (4.1 of 6.0 GB). Quit and pause it?" **(call)**;
  - the helper treats EOF on its stdin, which happens when the app dies, as a pause;
  - Resume first checks the record's pid: a still-running helper for that folder is stopped before a new one
    starts, so two `hf` processes never share a folder.
- **Disk:** the helper refuses before starting unless the destination volume has the missing bytes plus 2 GiB
  free.
- **One install at a time.** Others wait in a small queue on the Models screen. Installs run alongside image
  jobs and chats.
- **Remove:**
  - only for folders whose record says `complete`, and never for a symlink;
  - moves the folder to the Trash after a confirmation that names it and its size;
  - the Settings line becomes: "Qwartz adds and removes only the folders it installed. Your own folders and links
    are never changed."
- **Gated or private repos:** the helper passes on HF's error ("Access denied. This repository requires
  approval.") with a link to the repo page. It works when the login or the Settings token has access.

### C. Folder scan for two kinds of models, with real completeness

`registry.scan_custom` (image worker), `scan_chat` (chat worker) and `hub scan` share one look at each folder
through `catalog.py`:
- **Routing:**
  - an image folder goes to the image worker's `models`;
  - a chat folder (a `config.json` with a supported `model_type` and `model*.safetensors`) goes to the chat
    worker's model list;
  - **the image scan stops calling chat folders Unusable**, and the chat scan ignores image folders;
  - a folder that is neither is reported once, by the image scan as today, with the reason from `catalog.py`;
  - a `complete` `.qwartz-install.json` wins over the name rules for the kind and the base.
- **Completeness, for every folder, ours or the user's (call):**
  - a folder is incomplete if it has any `*.incomplete` under `.cache/huggingface/download/`;
  - a chat folder needs every file in `model.safetensors.index.json`'s weight map (or a single
    `model.safetensors`);
  - an image folder needs every shard named in each component's index, where an index exists;
  - an incomplete folder is listed as "Incomplete: N files missing (interrupted download?)" and can't be
    selected.

  This makes the existing image scan stricter, which is a deliberate change to its behaviour, with tests.

Built-in chat models live in the registry with pinned repos, as the image models do:
- `deepseek-v4-qwen3.5-9b`, labelled "DeepSeek-V4 Qwen3.5 9B": the quality default, thinking on, image tool
  on, context cap 32k tokens, reply cap 8k tokens, Qwen3.5's sampling defaults.
- `phi-3.5-mini`, labelled "Phi-3.5 mini": the fast default, no thinking, no tools, context cap 4k tokens on the
  16 GB tier, reply cap 2k tokens, Microsoft's example sampling (greedy).

A built-in counts as installed when a complete folder for its repo is in the models folder: by its record, or
else by the repo's folder name plus a matching `.cache/huggingface` commit. Other complete chat folders appear as
`custom:<name>` chat models, with settings taken from their template and config.

### D. Chat worker

- **One package and one framework, two roles.** The worker is started as `python -m qwartz --role chat
  --engine mlxlm|fake`.
  - The server gets a command table and an engine interface **per role**.
  - It keeps the reader thread, one work command at a time, `busy`, and the cancel Event.
  - The image role keeps its behaviour, except the stricter scan from C.
  - The chat worker logs to `chat-worker.log`.
  - The app starts it when the Chat screen first opens, without loading a model **(call)**. The model loads on
    the first send.
- **PROTOCOL.md first:** a "Chat worker" section.
  - Commands: `hello`, `stats`, `cancel` and `shutdown` (as today); `load {model}`; `unload`; and
    `chat {model, messages, tools?, think, sampling?, max_tokens, context_limit, cache_key}` (work).
  - Events: `ready {role: "chat", protocol, pid, engine}` (no `families`); `prompt_progress {done, total}`;
    `chat_delta {channel: "reasoning"|"answer", text}`; `tool_call {call_id, name, arguments}`;
    `tool_call_error {raw, reason}`; and `chat_done {finish_reason: stop|length|tool_calls|cancelled,
    prompt_tokens, generation_tokens, prompt_tps, generation_tps, peak_memory}`.
  - **New error codes**, added to the table: `unsupported`, `too_big` and `context_full`. `context_full`
    carries `prompt_tokens` and `limit`.
- **Messages:** `{role: system|user|assistant|tool, content, reasoning_content?, tool_calls?: [{id, name,
  arguments: <object>}], tool_call_id?}`.
  - The app sends the reasoning of the assistant turns in the current tool loop, so the Qwen template can render
    it.
  - Tool arguments are always objects.
  - When a chat switches model, the app converts the transcript to what the target can take **(call)**. For Phi:
    tool calls and results become one short assistant line ("Made an image: …"), and reasoning is dropped.
- **Stateless requests, with a prompt cache:**
  - each `chat` carries the whole transcript, and the app owns it;
  - the worker keeps the prompt cache of the last conversation, under `cache_key` = `<chat id>:<model key>`, so
    the next turn only prefills what's new;
  - Qwen3.5's cache can't be trimmed, so the worker snapshots it at the end of each user turn, before the
    thinking tail, the way `mlx-lm`'s server does (`LRUPromptCache`);
  - **on `unload`** the worker saves that snapshot to
    `~/Library/Caches/qwartz/prompt-cache/<cache_key>.safetensors`, so the turn after an image doesn't re-read
    the conversation. **(builder: measure; if re-prefilling a 4k-token chat takes under about 2 s, skip the
    file.)**
- **Load:** `mlx_lm.load(<local folder>)` only. It is never given a repo id, so it never downloads behind the
  protocol. The folder is checked first: complete (C), supported `model_type`, no `model_file` key, and not
  `too_big` for this Mac. `trust_remote_code` is always off.
- **Thinking:** `enable_thinking` is passed explicitly on every request. When it is on, the output starts inside
  the reasoning, and the worker splits the channels at `</think>`.
- **Tools:**
  - **Request:** when `tools` are given and `tokenizer.has_tool_calling`, they go to
    `apply_chat_template(tools=...)`. Sending tools to a model without tool calling gets `unsupported`; the app
    never does it.
  - **Parsing:**
    - outside the reasoning, on the tool-call start marker, the worker buffers to the end marker and parses with
      `tokenizer.tool_parser`;
    - a call that parses emits `tool_call`;
    - one that doesn't parse emits `tool_call_error` with the raw text;
    - either way the turn ends with `finish_reason: tool_calls`;
    - markers inside the reasoning are left as reasoning text.
  - **Cut off:** a call cut off by `max_tokens` ends with `length` and is reported as an error with Retry.
- **Context:** if the prompt exceeds `context_limit`, the worker returns `context_full` with the counts. The app
  then drops the oldest turns in one chunk, down to about 75% of the cap, keeping the system prompt and the last
  user message, and retries once. Dropping in a chunk means the untrimmable cache is rebuilt rarely, not every
  turn. The transcript shows "Older messages were left out to fit."
- **Cancel:** checked on every token and in `prompt_progress_callback`; the worker closes the generator and
  sends `chat_done` with `cancelled`.
- **Fake engine:** a deterministic token stream, a reasoning channel when `think` is set, and a `tool_call` only
  when the **last message is a user message** containing `draw` or `image`. A tool result never triggers
  another call, so agent tests don't run to the cap. The magic word `badcall` produces a `tool_call_error`.

### E. Memory: one GPU lease, and the user's rule

The Mac has one GPU, and 16 GB doesn't hold a Qwen-Image job next to a chat model. So the app has one
**`ComputeArbiter`**. At most one of these runs at a time: an image job (from `JobQueue`) or a chat generation
(one worker `chat` command, **not** a whole agent turn, so the agent's own image never waits on itself).

- **Order (call).**
  - A chat generation goes ahead of image jobs that haven't started. A message sent during a batch runs right
    after the current image, not after the whole queue.
  - Image jobs keep their FIFO order, and the agent's images queue behind the user's.
  - The chat shows "Waiting for the image to finish"; the queue shows "Waiting for the chat reply to finish".
    Stop in the chat releases at once.
- **When an image job gets the lease:** if a chat model is loaded, and the rule is on or the image's peak plus
  the chat model's resident memory exceeds the budget, the chat worker gets `unload`. The app waits for the ack,
  which comes after the prompt cache is saved, and then the job runs.
- **When a chat generation gets the lease:** if the chat model isn't loaded, then before it loads, and if an
  image model is loaded and its resident memory plus the chat model's resident memory and context exceeds the
  budget, the app unloads the image model first and says so in the chat's status line.
  - Z-Image (2.3 GB) plus the big chat model (about 5.3 GB) stays loaded; Qwen-Image (about 10 GB) is unloaded.
  - This unload must work while image jobs are queued. Today `AppModel.unload()` refuses then, so the arbiter
    gets its own path that only requires that no image job **holds the lease**.
  - A built-in download doesn't take the lease, and the image worker keeps its model loaded through it. If the
    image model has to go, the chat waits for the download to end (its status line says so), then unloads it;
    a download waits for that unload before it starts **(call)**.
- **The budget** is `max_recommended_working_set_size`: 12.7 GB here, reported by the image worker.
- **The setting** "Chat model memory during image jobs" offers **Free it** (the default) or **Keep it when both
  fit**. Even when kept, chat and images never run at the same time.
- **Failure isolation:**
  - if the chat worker doesn't acknowledge `unload` within 10 s, or has crashed, the app kills the chat worker
    process and the image job runs anyway;
  - chat errors never reach `JobQueue`'s worker-exit path, so they never drop the image queue;
  - an image worker crash never touches the chat transcript.
- **Idle unload** (an existing setting) applies to each worker's model with its own idle clock.
- **The status bar** shows each worker's memory and state.

### F. Agent loop (app side)

- **`ChatModel` drives the loop.** It sends `chat` with `tools: [generate_image]` when the model has tool calling
  and the chat's **Image tool** switch is on. The switch is on by default for the big model, and disabled for
  Phi with "Phi can't use tools". Tools stay in every request of a chat, so the cached prompt stays valid.
  Toggling the switch rebuilds the cache once, which is accepted.
- **Tool:** `generate_image(prompt: string, width?: int, height?: int, seed?: int, count?: int = 1, max 4)`.
  - **Which image model (call):** Settings → Chat has **"Images from chat use: [model]"**. It defaults to the
    default Generate model, which on 16 GB is Z-Image Turbo, and lists only downloaded or installed models. It
    does not follow the live Generate form: no init image, no batch count, no steps override.
  - **Parameters:** the model's default steps and guidance; size from the arguments, else the model's default,
    snapped to its multiple and clamped to its range; a random seed unless one is given; low-RAM per Settings.
  - **No silent downloads:**
    - if the chosen model isn't downloaded, the tool result says so;
    - the card offers "Download Z-Image Turbo (5.9 GB)?", which asks first, like Generate;
    - nothing downloads without the user.
  - Bad arguments become a tool result explaining the problem, not an error.
- **On `tool_call`:**
  - A card appears ("Making an image: <prompt>", with its own progress).
  - The jobs go into the shared `JobQueue` tagged with the chat as their owner. `JobQueue` gains per-job
    completion (result or error) for an owner, and cancel-by-owner.
  - The jobs are recorded in History with `source: "chat"`. This is a new optional `HistoryItem` attribute, a
    lightweight migration like `initImage`. They don't take over Generate's result strip.
  - The finished images show in the card (click opens them, with Reveal and Reuse).
  - A `tool` message with the result goes back: file names, size, seed, model and seconds, or the error.
  - Then a new `chat` lets the model answer. The model can't see the image; it knows only the result text.
- **On `tool_call_error`:** a `tool` message goes back: "Couldn't read that tool call (<reason>). Call
  generate_image again with a prompt." It counts toward the limit.
- **Limits:** at most 4 tool calls per user message. Further calls are not run; each gets the tool result "Limit
  reached: at most 4 images per message. Tell the user what you made." The tools stay in the request (see
  above). **Stop** cancels the reply, the agent's queued images and the continuation.
- **Chat worker crash:**
  - the Chat screen shows a banner with the summary and **Restart**;
  - sending a message restarts it automatically **once per user message** **(call)**;
  - a second crash in the same message stops with the banner, so a model that is OOM-killed on load can't loop;
  - the tool budget belongs to the user message and survives a Retry.
- **Default system prompt** (editable per chat): one short paragraph saying it runs locally in Qwartz on the
  user's Mac, can make images with `generate_image`, should write vivid detailed prompts, and should describe
  what it made from the tool result.
- **The pass bar for the real model (call):**
  - Recon checked the template, not this finetune's behaviour. The real run sends 10 varied image requests with
    thinking on, and at least 9 must produce a valid `generate_image` call.
  - Below that, the builder tries a lenient parser (JSON arguments and the template's JSON fallback form) and a
    system-prompt example, and then measures again.
  - If it is still below 9 of 10, the builder stops and asks the user, because the default model is the user's
    choice.

### G. Screens (the user will design the final UI; keep views thin and standard)

The sidebar becomes Generate, Edit, History, **Chat**, **Models**.

**Models:**
```
[ Search Hugging Face, or paste a repo, URL or hf download line ]  [Chat|Image|All]  [Sort: Downloads ▾]
Installing  DeepSeek-V4 Qwen3.5 9B  ███████░░░ 4.1 / 6.0 GB · 38 MB/s · 50 s   [Cancel]
Installed   ● DeepSeek-V4 Qwen3.5 9B   chat · 6.0 GB · default (quality)          [Reveal] [Remove]
            ● Z-Image Turbo q4         image · 5.9 GB · Hugging Face cache
            ● Qwen-Image-2.1-Heretic   image · 9.6 GB · your folder (link)        [Reveal]
            ✕ my-half-download         Incomplete: 2 files missing (interrupted download?)
Paused      phi_3_5_mini_instruct_4bit  1.2 / 2.2 GB                             [Resume] [Discard]
Results     mlx-community/Qwen3.5-9B-OptiQ-4bit   chat · 4-bit · 5.6 GB · fits · ↓12k   [Install]
            someone/Qwen3.5-9B-GGUF                ✕ GGUF needs llama.cpp
Detail      files, total size, license, gated, Open on Hugging Face,
            hf download mlx-community/... --revision 1a2b... --local-dir ~/.config/qwartz/models/...  [Copy]
```
"Only what Qwartz can run" is on by default. Unrunnable rows are shown dimmed with their reason when it's off.
The data comes from `hub scan`, `search` and `inspect`, never from a worker.

**Chat:**
```
Chats          | [DeepSeek-V4 Qwen3.5 9B ▾] [Think ✓] [Image tool ✓] [⚙ system prompt, sampling, limits]
 Lighthouse… ← | You: make me a moody lighthouse at dusk
 Recipe idea   | ▸ Thought for 9 s
 + New chat    | [image card: "a lone lighthouse…" ▓▓▓ 1024×1024 · seed 4821 · 6.1 s]
               | Here it is: I went for cold teal water and a warm…
               | [ Message…                                   ] [Send ⏎ / Stop]
               | 18 tok/s · 1.3k / 32k context · 5.3 GB · unloaded while images generate
```
- Enter sends, Shift+Enter adds a new line. Markdown is rendered (inline styles and code blocks).
- Reasoning folds under "Thought for N s" (open while it streams).
- Errors appear inline with Retry.
- With no chat model installed, the screen offers the two defaults: "Install DeepSeek-V4 Qwen3.5 9B (6.0 GB)"
  and "Install Phi-3.5 mini (2.2 GB)".
- **Persistence:** SwiftData in its own store, `Chats.store` (Chat; ChatMessage with role, text, reasoning,
  tool calls, image paths and stats), kept in memory under tests.

**Worker status:** the banner, the status bar and the Worker menu show both workers (Image and Chat), each with
its own state, memory, log window and Restart.

**Settings:**
- **Hugging Face:**
  - "Signed in as <name> (from `hf auth login`)" or "Not signed in", from `hub whoami`.
  - An optional token field.
- **Chat:** "Images from chat use", and the memory setting from E.

### H. Token (call)

- **Storage:** a token entered in Settings is stored in `~/Library/Application Support/Qwartz/hf_token` with mode
  0600, the same protection as `hf`'s own token file. Keychain waits for M6, when the app is signed: ad hoc
  builds would prompt after every rebuild, and block hosted tests. Tests inject a token store.
- **Every child gets a clean token environment.** For both workers and the hub helper, the app strips
  `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` and `HUGGING_FACE_API` from the inherited environment.
  - When a Settings token exists, it is added back as `HF_TOKEN` for the hub helper and the image worker (whose
    built-in downloads then use it too).
  - Otherwise huggingface_hub uses the `hf auth login` file, which is the user's case today.
  - The token never appears in argv, logs or fixtures. A test greps the logs for `hf_`.
- **The `.env` token** is never read by the app. The builder may use it only in its own shell for live checks,
  exported as `HF_TOKEN` inside the same command and never echoed or written anywhere. Both default repos are
  public, so it is a fallback for rate limits only.

## Testing and verification

- **Worker (pytest, no weights, no network):**
  - catalog rules on fixtures: the two defaults, a GGUF tagged mlx, an mflux repo, a built-in image repo, a
    bitsandbytes repo, an unsupported `model_type`, a bf16 repo and a VLM;
  - pasted-line parsing;
  - hub `scan`, `search`, `inspect` and `whoami` on fixtures;
  - `install` with the fake `hf`: the record written first; progress; cancel then resume; stdin EOF as pause; a
    stale pid on Resume; discard; disk refusal; the rename only when complete; collision naming; patterns; the
    error pass-through;
  - both scans with complete and incomplete folders of both kinds;
  - the chat server with the fake engine: streaming channels, tool calls and `tool_call_error`, cancel
    mid-stream and during prefill, `busy`, load and unload, `context_full`, `too_big`, and an image-role
    regression run.
- **App (Swift Testing, fake workers and the fake helper):**
  - Codable for the new events;
  - an undecodable line or an unknown terminal event that has an id fails its request instead of hanging, and a
    work command clears `activeWork`;
  - `request` timeouts;
  - the `HubClient` process runner: lines, cancel, a crash mid-install, the env stripping;
  - the Models screen flows;
  - a second `WorkerClient` with the chat role;
  - the arbiter:
    - one GPU user at a time;
    - an image job unloads chat (rule on) and waits for an active generation;
    - a chat message during a batch runs after the current job;
    - the agent's image doesn't deadlock;
    - chat load unloads Qwen-Image while jobs are queued;
    - an unload timeout kills the chat worker and the image job still runs;
    - a chat crash leaves the image queue intact;
  - the agent loop end to end: tool call → owner-tagged image job → tool result → continuation; plus the 4-call
    limit, `badcall`, Stop, and the "not downloaded" tool result;
  - chat persistence and History `source`;
  - render smoke tests for the new screens, including empty states.
- **Real run** (downloads: about 8.2 GB for the two defaults and nothing else; disk 8.2 GB; RAM 2.2 to 6 GB per
  model; within the 20 GB ground rule, and the size was told to the user on 2026-12-13). Each item below is
  recorded in RECON §17:
  1. Install the big default through the app; this is also the progress spike. Cancel it at about 30% and
     resume. Quit during the Phi install, relaunch and resume.
  2. Chat with each model: load time, prefill speed and tok/s.
  3. Agent eval: 10 image requests with thinking on must give at least 9 valid calls (F). The images are made
     with Z-Image.
  4. The memory rule: by log timestamps, the chat worker's unload ack comes before the image job's first step.
     Its process footprint (`phys_footprint`) is under 1 GB by then. It reloads after.
  5. Qwen-Image-2.1 Turbo with the big chat model (already cached, no download): the chat load unloads Qwen
     first; no process is killed; swap noted.
  6. The prompt cache restored after an unload gives the same greedy continuation as no unload.
  7. SIGKILL each worker during the other's work: the other carries on.
  8. No `hf_` in any log.
- **Commits:** M7 (installer) and M8 (chat worker, arbiter, image tool) are each committed on `main` with tests,
  the build and a short note.
- **Docs:** PROTOCOL.md first; RECON §17 with the recon facts and the real-run numbers. CLAUDE.md gets the
  status, the layout and the override of the brief's "one model in memory, one job at a time" (now one model per
  worker, two workers, one GPU lease). BRIEF.md stays verbatim.

## Left to the builder

The prompt-cache file decision after measuring; how to read mlx-lm's supported model types without importing it;
markdown rendering details; layout details within the sketches above; the exact system-prompt wording;
folder-name collision details; `request` timeout values; and how `AppModel` holds two worker slots (a generic
slot type, or a chat-owned client).
