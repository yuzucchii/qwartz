# Worker protocol (v1)

This file is the **single source of truth** for how the app talks to its Python processes:
- the **image worker** (`python -m qwartz --role image`, mflux), the sections from Transport to Commands;
- the **chat worker** (`python -m qwartz --role chat`, mlx-lm), which uses the same envelope with its own commands ([Chat worker](#chat-worker));
- the one-shot **hub helper** (`python -m qwartz.hub`), which searches Hugging Face and installs models ([Hub helper](#hub-helper-one-shot-python--m-qwartzhub)).

Change this file first, then `worker/src/qwartz/protocol.py` (and `server.py`, `hub.py`) and the Swift `WorkerClient` and `HubClient`. The worker's tests (`worker/tests/`) exercise every rule below with the fake engines, the fake hub backend and a fake `hf`.

## Transport

- The app launches `worker/.venv/bin/python -m qwartz [--role image|chat] [--engine …]` directly, with no shell and no `uv`. `--role` defaults to `image`. `--engine` takes `mflux` or `fake` for the image role and `mlxlm` or `fake` for the chat role; any other pair exits with code 2 (an argparse error) before `ready`.
- `--engine fake` speaks the same protocol without weights: the image role draws placeholder images and the chat role streams a fixed reply ([Fake chat engine](#fake-chat-engine---engine-fake)). `--fake-step-delay SECONDS` sets the pause per image step (default 0.05) or per chat word (default 0.02).
- **stdin:** requests. **stdout:** events. Both are JSON Lines: one UTF-8 JSON object per line, `\n`-terminated. The worker flushes after every event.
- Split lines on the `\n` byte only. The worker writes non-ASCII text unescaped (`ensure_ascii=False`), so a string can contain U+2028, U+2029 or U+0085, which line APIs such as Swift's `AsyncLineSequence` treat as line breaks.
- **stderr:** human-readable logs only (Python logging, tqdm bars, `print`, tracebacks). The app writes it to a rolling log file and never parses it.
- At startup the worker duplicates fd 1 for the protocol, points fd 1 at stderr, and sets `sys.stdout = sys.stderr`. Anything else that writes to stdout ends up in the log.
- In the same way, before any engine is imported, the worker duplicates fd 0 for its request reader (a descriptor child processes don't inherit), points fd 0 at `/dev/null` and sets `sys.stdin` to `/dev/null`. Library code that reads stdin (`input()`, such as transformers' remote-code prompt) gets end of file at once, so it can never take a request or block the worker. The app still writes requests to the worker's stdin pipe as before.

## Envelope

Every message has `"v": 1`.

- A request has `"id"` (a non-empty string, chosen by the app and unique per worker session) and `"cmd"`. Every other key is a parameter. JSON `null` means "not given".
- Every reply echoes the id, so it must be valid Unicode. JSON escapes can write a lone surrogate (`"\ud800"`), which can't be written as UTF-8. Such an id counts as no usable id: the line gets `bad_request` with `id` null and the message `Request "id" is not valid Unicode.`, and the worker keeps serving.
- An event has `"event"` and `"id"`: the id of the request it answers, or `null` for unsolicited events (`stats` after work) and for errors about lines that had no usable id.
- The app must ignore unknown event types and fields. The worker ignores unknown request fields. One exception: a command that isn't work gets exactly one reply (`cancel` gets none), so an event of an unknown type that answers one fails that request in the app instead of leaving it to time out.
- Paths are absolute POSIX paths. The app chooses every output path, and the worker creates missing parent folders.

## Concurrency

This is the image worker's table. The chat worker's is in [Chat worker](#chat-worker). A command that isn't in the worker's own table gets `unknown_command`: `chat` sent to the image worker, or `generate` sent to the chat worker.

| Kind | Commands | Behaviour |
|---|---|---|
| Immediate | `hello`, `models`, `stats`, `cancel` | Answered at once by the reader thread, even while work runs. `models` scans the custom models folder on a thread of its own, so an immediate command sent after it may be answered first; match answers by `id`. |
| Work | `download`, `load`, `unload`, `generate`, `edit` | One at a time. A work command sent while another is accepted and unfinished gets `error` with code `busy`. The **app owns the queue.** |
| Shutdown | `shutdown` | Cancels the running work, waits for it to end, then answers `bye` and exits with code 0. |

- Every `generate` and `edit` ends with exactly one terminal event: `done`, `cancelled` or `error`. `download` ends with `downloaded`, `cancelled` or `error`; `load` with `loaded`, `cancelled` or `error`; `unload` with `unloaded` or `error`.
- After every `load`, `unload`, `generate` and `edit`, whether it succeeded or not, the worker sends an unsolicited `stats` event.
- The worker accepts the next work command **before** it sends a terminal event, so the app can send its next job as soon as it reads one. (The unsolicited `stats` may then arrive after the next job's first events.)
- If stdin closes, the worker cancels any running work and exits with code 0.
- If an unexpected exception escapes the worker's request loop, the worker logs it to stderr and exits with code 1 at once, so the app sees an unexpected exit (a crash it can restart) rather than an abort at interpreter shutdown.

## Commands

### hello, then ready

```json
→ {"v":1,"id":"1","cmd":"hello"}
← {"v":1,"id":"1","event":"ready","protocol":1,"pid":4242,"role":"image","families":["qwen21","z_image"],
   "engine":"mflux","mflux":"0.24.0","mlx":"0.32.5","python":"3.13.18","chip":"Apple M5","ram_gb":16,"gpu_working_set_gb":12.7,
   "models_dir":"/Users/me/.config/qwartz/models"}
```

`role` is `"image"` here and `"chat"` for the chat worker. `engine` is `"mflux"` or `"fake"`. With the fake engine, `mflux` and `mlx` are null. `models_dir` is the custom models folder the worker scans (see `models`), or null when it scans none. The worker gets it from `--models-dir PATH`; run by hand without that flag, it uses `$XDG_CONFIG_HOME/qwartz/models`, else `~/.config/qwartz/models`.

### models

```json
→ {"v":1,"id":"2","cmd":"models"}
← {"v":1,"id":"2","event":"models","models":[
    {"key":"z-image-turbo","family":"z_image","label":"Z-Image Turbo","default_steps":9,"min_steps":1,
     "guidance":false,"guidance_range":null,"modes":["img2img","txt2img"],"size_multiple":16,
     "min_size":128,"max_size":2048,"max_references":0,"rgba":false,
     "checkpoints":[{"repo":"mflux-community/z-image-turbo-mflux-q4","revision":"f427e257…","bits":4,"bytes":5902988435,"cached":false}],
     "custom":false,"base":null,"resident_gb":2.3,"peak_gb":6.6},
    {"key":"custom:Qwen-Image-2.1-Heretic-mlx-4bit","family":"qwen21","label":"Qwen-Image-2.1-Heretic-mlx-4bit","default_steps":40,…,
     "checkpoints":[{"repo":"/Users/me/models/Qwen-Image-2.1-Heretic-mlx-4bit","revision":null,"bits":4,"bytes":10282147581,"cached":true}],
     "custom":true,"base":"qwen-image-2.1","resident_gb":10.3,"peak_gb":15.0},
    …],
   "unusable":[{"name":"my-flux-finetune","path":"/Users/me/.config/qwartz/models/my-flux-finetune",
                "problem":"Based on FLUX, which Qwartz doesn't support yet."}]}
```

- `modes` is a subset of `txt2img`, `img2img` (generate with `init_image`), `edit` and `mask` (edit with `mask_path` or `auto_mask`).
- `guidance: false` means the model runs without CFG. The app must then send `guidance: null` and no negative prompt.
- The first checkpoint is the default. `cached` says whether its weights are complete on disk.
- `resident_gb` and `peak_gb` are the model's measured MLX memory between jobs and at its peak, in GB (RECON §8), or null when unknown. A custom model has its base's figures. The app uses them for the memory rule and the hub helper for the fit label.
- **Custom models** come from the folder in `ready.models_dir`, scanned again on every `models` request. Each folder in it, or symlink to a folder, is one candidate; hidden entries (such as `.installing-*` staging folders) and files are ignored. A folder that holds a **chat model** belongs to the chat worker and appears in neither list: a folder without mflux's component layout whose `config.json` has a `model_type` mlx-lm runs, or a complete `.qwartz-install.json` that says `"kind": "chat"`. It needs `model*.safetensors` files at its top to load (mlx-lm reads nothing else, `utils.py:449`); without them it is a chat folder that can't load, and the hub helper's `scan` lists it in `chat_unusable` with "No model*.safetensors weights; mlx-lm 0.32.2 can't load this layout." A usable image folder is listed with key `custom:<folder name>`, `custom: true`, `base` (the built-in model it was made from) and that model's rules (sizes, steps, guidance, modes). Its one checkpoint is its own folder (resolved through symlinks), with `bits` from the saved quantization and `bytes` the size of its `.safetensors` files. Built-in models have `custom: false` and `base: null`.
- How the base is found, first match wins: `qwartz.toml` in the folder (`base = "<registry key>"`, optional `label = "…"`); `mflux_model.json` (`base_model`, else `model_name` when it is a registry key or one of its aliases, compared without case and with spaces or underscores read as hyphens); a complete `.qwartz-install.json` with a non-null `base` (written by the hub helper's `install`); then the folder name (a ControlNet name is unusable before this search), searched for mflux's names for each model (`qwen-image-2.1-turbo`, `qwen-image-2.1`, `z-image-turbo` and their aliases; turbo names win).
- A candidate that can't run is listed in `unusable` with a `problem` written for the user: base unknown, a family Qwartz doesn't run yet (including ControlNet variants: "ControlNet" in the entry's name or, for a symlink, its target's name, however it's spelled; or an `mflux_model.json` whose `model_name` isn't a model Qwartz knows, in any of its spellings), missing weights (`transformer`, `vae` or `text_encoder` without `.safetensors`), an incomplete download (below), a bad `qwartz.toml`, a language model mlx-lm can't run (a `config.json` `model_type` it doesn't implement, in a folder without any of mflux's component folders: "mlx-lm 0.32.2 doesn't support model type 'nonesuch'.", as `catalog` words it for repos), or a symlink to a missing folder. `unusable` is `[]` when there is nothing to report, including when the folder doesn't exist.
- **Completeness** applies to every folder, whoever put it there, and the chat worker and the hub helper's `scan` use the same rules (`catalog.inspect_folder`):
  - `*.incomplete` files under the folder's `.cache/huggingface/download/` (at any depth) mean an `hf download` is running or was interrupted: "Incomplete: 1 file still downloading or interrupted." ("2 files", and so on).
  - One kind doesn't count: an **empty** `.incomplete` file last modified more than an hour ago, **while no `*.lock` file in the same folder is held**. Age alone doesn't show that a download ended: a live xet download can keep its marker empty, at its start time, for the whole transfer (RECON §17). huggingface_hub holds a file's `.lock` for its whole download (`file_download.py:1503`), so a free lock means no download of that folder is running. "Held" is tested with a non-blocking **shared** `flock` on a read-only descriptor, released at once; a missing `.lock` counts as free. huggingface_hub's lock is exclusive (`filelock/_native/_unix.py:72`), so a download still reads as held, while two scans probing the same `.lock` at once don't read each other as a download. Such a marker is a leftover from an attempt that ended (a working folder on this Mac holds eight of them, RECON §17), and the shard checks below still catch a file that never arrived.
  - This is a heuristic. A live download by a tool that doesn't hold those locks, of a file no index or shard name accounts for, reads as complete once its empty marker is an hour old.
  - A chat folder needs every file named in its `model.safetensors.index.json`'s `weight_map`; an image folder, the same for each component subfolder. Without a usable index, shard names that carry their count must all be there, from 1 to N (`model-00001-of-00003.safetensors` needs `…-00002-…` and `…-00003-…`; in a chat folder only `model*` names count, the only ones mlx-lm loads). Other names, a single `model.safetensors` or mflux's `0.safetensors`, can't show a gap. Otherwise: "Incomplete: 2 files missing (interrupted download?)" ("1 file missing", and so on). An index is not usable, as mflux decides (`weight_loader.py:221-246`), when it is missing or unreadable, its `weight_map` is empty, or it names anything but a file beside it (an absolute path, `..`, a subfolder).

### download

```json
→ {"v":1,"id":"3","cmd":"download","model":"z-image-turbo","checkpoint":null}
← {"v":1,"id":"3","event":"download_progress","bytes":1048576,"total":5902988435}
← {"v":1,"id":"3","event":"downloaded","model":"z-image-turbo","checkpoint":"mflux-community/z-image-turbo-mflux-q4","path":"/Users/…/snapshots/f427e25…","bytes":5902988435}
```

- `checkpoint` is a Hugging Face `org/name`, an absolute local path, or null (the model's default).
- At most one `download_progress` event is sent every 0.25 s, plus one when the download completes. A checkpoint that is already complete on disk sends no progress at all, and it needs no network.
- Before downloading, the worker checks free disk space (the missing bytes plus 2 GiB of headroom) and answers `disk_full` if there isn't enough.
- After a cancel or a failure, files that finished downloading are kept, so the next `download` or `load` fetches only what is missing. A file that was cut off starts over, because huggingface_hub doesn't resume.

### load

```json
→ {"v":1,"id":"4","cmd":"load","model":"qwen-image-2.1-turbo","checkpoint":null,"quantize":null,
   "low_ram":true,"compute_precision":null,"small_text_encoder":false,"loras":[]}
← {"v":1,"id":"4","event":"download_progress",…}            (only if the weights are not cached)
← {"v":1,"id":"4","event":"loaded","model":"qwen-image-2.1-turbo","checkpoint":"mflux-community/qwen-image-2-1-turbo-mflux-q4","bits":4,"lazy":true}
← {"v":1,"id":null,"event":"stats",…}
```

| field | type | meaning |
|---|---|---|
| `model` | string, required | a key from `models`, built-in or `custom:<name>` (the folder is scanned again first) |
| `checkpoint` | string or null | as for `download`. A custom model only takes null or its own folder |
| `quantize` | 3, 4, 5, 6, 8 or null | quantize at load. Null for pre-quantized checkpoints, which carry their own bits |
| `low_ram` | bool, default false | small MLX cache limit and tiled VAE decode |
| `compute_precision` | `"float16"`, `"bfloat16"` or null | null keeps mflux's default. M1-family Macs use `"float16"` |
| `small_text_encoder` | bool, default false | Qwen-2.1 only: Qwen3.5-0.8B text encoder (English only; no auto-mask, enhance or verify) |
| `loras` | list of `{"path","scale"}` | applied at construction. Reserved; the UI doesn't expose it yet |

- Loading replaces any model already loaded.
- With `lazy: true`, mflux reads the weights during the first job, so that job is slower and memory grows then. Watch `stats`, not `loaded`.

### generate (text-to-image, image-to-image)

```json
→ {"v":1,"id":"5","cmd":"generate","prompt":"a lighthouse at dusk","negative_prompt":null,"seed":42,
   "steps":null,"guidance":null,"width":1024,"height":1024,"init_image":null,"image_strength":null,
   "scheduler":null,"output_path":"/Users/me/Pictures/Qwartz/5.png","preview_every":0}
← {"v":1,"id":"5","event":"progress","step":1,"of":9,"elapsed":4.1,"preview_path":null}
← {"v":1,"id":"5","event":"done","path":"/Users/me/Pictures/Qwartz/5.png","metadata_path":"/Users/me/Pictures/Qwartz/5.metadata.json",
   "seconds":38.2,"seed":42,"width":1024,"height":1024,"peak_memory_gb":7.9}
```

| field | type | meaning |
|---|---|---|
| `prompt` | string, required, non-empty | |
| `negative_prompt` | string or null | only for models with `guidance: true`. `""` counts as null |
| `seed` | int 0 … 2³²−1, required | |
| `steps` | int or null | null uses the model's `default_steps`. Allowed range: `min_steps` to 200 |
| `guidance` | number or null | only for models with `guidance: true`, within `guidance_range` |
| `width`, `height` | int, default 1024 | multiples of `size_multiple`, within `min_size` to `max_size` |
| `init_image` | path or null | image-to-image. Needs `img2img` in `modes` |
| `image_strength` | 0 ≤ s < 1, or null | **how strongly `init_image` shapes the result**: 0 means no influence, higher keeps more of it (mflux img2img semantics; null means 0.4). Needs `init_image` |
| `scheduler` | null | only the model's default scheduler for now |
| `output_path` | path, required | `.png`, `.webp`, `.tif`, `.tiff`, `.jpg` or `.jpeg`. RGBA models (`rgba: true`) refuse JPEG |
| `preview_every` | int ≥ 0, default 0 | write a preview every N steps (0 means off). Each preview costs a VAE decode |

- `progress` comes after each finished step (`step` is 1-based). `preview_path` is `<output stem>_step<N>.png` next to the output, or null.
- `metadata_path` is `<output path without its suffix>.metadata.json`. It holds the full settings and is what "Reuse settings" reads.
- For Qwen-2.1, `init_image` with `image_strength = s` runs as an edit with `references=[init_image]` and `strength = 1 − s`.

### edit (reference editing; models with `edit` in `modes`)

```json
→ {"v":1,"id":"6","cmd":"edit","prompt":"make the jacket dark green","seed":7,"steps":null,"guidance":null,
   "references":["/a.png","/b.png"],"mask_path":null,"auto_mask":null,"strength":1.0,"output_resolution":1024,
   "width":null,"height":null,"use_kv_cache":true,"use_step_cache":false,"enhance_prompt":false,
   "verify":false,"verify_retries":0,"output_path":"/…/6.png","preview_every":0}
```

| field | type | meaning |
|---|---|---|
| `references` | 1 … `max_references` paths, required | the **first** is the image being edited. With no `width` or `height`, the **last** one sets the aspect ratio |
| `mask_path` | path or null | white is repainted, black is kept. Needs `mask` in `modes` |
| `auto_mask` | string or null | a **text description** of the region to repaint ("the red shirt"). Ignored when `mask_path` is set |
| `strength` | 0 < s ≤ 1, default 1.0 | **amount of change to the first reference**: 1 starts from pure noise, lower keeps more of the source. Note this runs the opposite way to `image_strength` |
| `output_resolution` | int, default 1024 | pixel budget (side of a square of equal area) for automatic sizing and for resizing references. A multiple of `size_multiple` |
| `width`, `height` | both or neither | explicit output size |
| `use_kv_cache` | bool, default true | |
| `use_step_cache` | bool, default false | needs `use_kv_cache`. Has no effect under 10 steps (Turbo) |
| `enhance_prompt`, `verify` | bool, default false | use the text encoder's chat head |
| `verify_retries` | int 0 … 10, default 0 | needs `verify` |

All other fields, and the events, are as for `generate`.

### cancel

```json
→ {"v":1,"id":"7","cmd":"cancel","target":"5"}
← {"v":1,"id":"5","event":"cancelled","at_step":3}
```

- The `cancelled` event carries the **target's** id. `at_step` is the last finished step, or null for downloads and loads.
- Work stops at the next step boundary (one step of latency at most). The loaded model **stays loaded**, and no output file is written.
- Cancelling an id that isn't the running work (finished, unknown, or never accepted) does nothing and sends no event.

### stats

```json
→ {"v":1,"id":"8","cmd":"stats"}
← {"v":1,"id":"8","event":"stats","model":"z-image-turbo","checkpoint":"mflux-community/z-image-turbo-mflux-q4",
   "mlx_active_gb":6.1,"mlx_cache_gb":0.4,"mlx_peak_gb":7.9}
```

These are the backend's memory figures only. The app measures system-wide metrics and the worker's own footprint (`proc_pid_rusage` on the worker's pid from `ready`).

### unload, shutdown

```json
→ {"v":1,"id":"9","cmd":"unload"}
← {"v":1,"id":"9","event":"unloaded"}
→ {"v":1,"id":"10","cmd":"shutdown"}
← {"v":1,"id":"10","event":"bye"}
```

## Chat worker

`worker/.venv/bin/python -m qwartz --role chat --engine mlxlm|fake [--models-dir PATH] [--fake-step-delay SECONDS]`

The chat worker runs one local MLX language model at a time with mlx-lm. It is a second process next to the image worker, so a crash in one never takes down the other, and the app can free the chat model's memory with one `unload` while images generate. Transport, envelope, `cancel`, `shutdown`, the reader thread, `busy` and the stdin rule are the image worker's. It **never downloads**: models reach the disk through the hub helper's `install`.

### Concurrency

| Kind | Commands | Behaviour |
|---|---|---|
| Immediate | `hello`, `stats`, `cancel` | Answered at once by the reader thread, even while work runs. |
| Work | `load`, `unload`, `chat` | One at a time; a work command sent while another is unfinished gets `busy`. |
| Shutdown | `shutdown` | As for the image worker. |

- Any other command, such as `models`, `download`, `generate` or `edit`, gets `unknown_command`.
- `load` ends with `loaded`, `cancelled` or `error`; `unload` with `unloaded` or `error`. Every `chat` ends with exactly one terminal event, `chat_done` or `error`. **A cancelled `chat` ends with `chat_done` and `finish_reason: "cancelled"`, not with `cancelled`.**
- After every `load`, `unload` and `chat`, whether it succeeded or not, the worker sends an unsolicited `stats` event.
- As in the image worker, the next work command is accepted before the terminal event is sent.

### hello, then ready (chat)

```json
→ {"v":1,"id":"1","cmd":"hello"}
← {"v":1,"id":"1","event":"ready","protocol":1,"pid":4243,"role":"chat","engine":"mlxlm","mlx":"0.32.5","mlx_lm":"0.32.2",
   "python":"3.13.18","chip":"Apple M5","ram_gb":16,"gpu_working_set_gb":12.7,"models_dir":"/Users/me/.config/qwartz/models"}
```

There is no `families` and no `mflux`. With the fake engine, `mlx` and `mlx_lm` are null. There is no `models` command either: the app gets the chat models from the hub helper's `scan` (`chat_models`), and the worker scans `models_dir` again on every `load`.

### load (chat)

```json
→ {"v":1,"id":"2","cmd":"load","model":"deepseek-v4-qwen3.5-9b"}
← {"v":1,"id":"2","event":"loaded","model":"deepseek-v4-qwen3.5-9b",
   "checkpoint":"/Users/me/.config/qwartz/models/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit","bits":4,"lazy":false,"context_limit":32768}
← {"v":1,"id":null,"event":"stats",…}
```

- `model` is a key from `scan`'s `chat_models` that is `installed`: `deepseek-v4-qwen3.5-9b`, `phi-3.5-mini` or `custom:<folder name>`. `checkpoint` is the model's folder.
- The worker calls `mlx_lm.load` with that **folder only**, never a repo id, so a load can't start a download. `trust_remote_code` is always off.
- Before any weights are read, the folder is checked:
  - it is complete ([models](#models), Completeness);
  - its `config.json` has no `model_file` key, since that needs custom Python code, which Qwartz never runs (`unsupported`). This comes first, as in mlx-lm, which never looks up such a folder's `model_type`;
  - its `model_type` is one mlx-lm 0.32.2 runs;
  - the model's `resident_gb` is not larger than `gpu_working_set_gb` (`too_big`: "DeepSeek-V4 Qwen3.5 9B needs about 6.1 GB; this Mac's GPU working set is 5.4 GB.").
- A built-in model that isn't installed gets `model_missing`. An unknown key, or a custom folder that can't be used, gets `bad_request` with the problem, except a folder whose `config.json` has a `model_file`, which gets `unsupported` (above).
- `lazy: false` means the weights are read during `load` (seconds for a 5 GB model), so the `stats` after `loaded` shows the real memory.
- `context_limit` is the model's default cap on prompt tokens (`chat_models[].context_limit`).
- Loading replaces any model already loaded, as if `unload` came first.

### chat

```json
→ {"v":1,"id":"3","cmd":"chat","model":"deepseek-v4-qwen3.5-9b",
   "messages":[{"role":"system","content":"You are running locally in Qwartz…"},
               {"role":"user","content":"make me a moody lighthouse at dusk"}],
   "tools":[{"type":"function","function":{"name":"generate_image","description":"Make an image on the user's Mac…",
             "parameters":{"type":"object","properties":{"prompt":{"type":"string"}},"required":["prompt"]}}}],
   "think":true,"sampling":null,"max_tokens":8192,"context_limit":32768,"cache_key":"6F1C2D3E-…:deepseek-v4-qwen3.5-9b"}
← {"v":1,"id":"3","event":"prompt_progress","done":0,"total":412}
← {"v":1,"id":"3","event":"prompt_progress","done":412,"total":412}
← {"v":1,"id":"3","event":"chat_delta","channel":"reasoning","text":"The user wants"}
   …
← {"v":1,"id":"3","event":"chat_delta","channel":"answer","text":"Making it now."}
← {"v":1,"id":"3","event":"tool_call","call_id":"k3V9xQ2aT","name":"generate_image","arguments":{"prompt":"a lone lighthouse on black rocks at dusk, …"}}
← {"v":1,"id":"3","event":"chat_done","finish_reason":"tool_calls","prompt_tokens":412,"generation_tokens":187,
   "prompt_tps":310.5,"generation_tps":21.4,"peak_memory":5.6}
← {"v":1,"id":null,"event":"stats",…}
```

The next `chat` in that tool loop sends the whole transcript again, now ending with the assistant turn and the tool's result:

```json
{"role":"assistant","content":"Making it now.","reasoning_content":"The user wants …",
 "tool_calls":[{"id":"k3V9xQ2aT","name":"generate_image","arguments":{"prompt":"a lone lighthouse on black rocks at dusk, …"}}]},
{"role":"tool","tool_call_id":"k3V9xQ2aT","content":"{\"ok\":true,\"model\":\"z-image-turbo\",\"images\":[…],\"seconds\":6.1}"}
```

| field | type | meaning |
|---|---|---|
| `model` | string, required | the loaded model's key. With no model loaded, or another one: `not_loaded` |
| `messages` | non-empty list, required | the whole transcript, oldest first (next table). The app owns it; between requests the worker keeps only the prompt cache |
| `tools` | list or null | OpenAI-style function objects, passed to the chat template unchanged: their keys, and the keys' order (templates write `tool \| tojson`, which keeps it, so the app sends a schema in the order it was written). Only for models with tool calling (`chat_models[].tools`); otherwise `unsupported`. An empty list counts as null, for every model |
| `think` | bool, default false | passed to the template as `enable_thinking` on every request. No effect on a model without thinking |
| `sampling` | object or null | `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repetition_penalty`, each a number or null. A null or missing key takes the model's default for this `think` (`sampling_think` or `sampling_plain`) |
| `max_tokens` | int 1 … 32768, required | cap on generated tokens, reasoning included |
| `context_limit` | int 256 … 131072, required | cap on prompt tokens. A longer prompt gets `context_full` |
| `cache_key` | non-empty string or null | names this conversation's prompt cache. The app sends `<chat id>:<model key>`. Null means no reuse |

`sampling` ranges: `temperature` ≥ 0 (0 is greedy); `top_p` 0 … 1 (0 and 1 turn it off); `top_k` an int ≥ 0 (0 is off); `min_p` 0 … 1 (0 is off); `presence_penalty` any number (0 is off; mlx-lm looks at the last 20 tokens); `repetition_penalty` > 0 (1 is off).

Each message:

| field | type | meaning |
|---|---|---|
| `role` | `system`, `user`, `assistant` or `tool`, required | |
| `content` | string, required | never null (Phi's template fails on null); `""` is allowed |
| `reasoning_content` | string, optional | assistant only. The app sends it only for the assistant turns after the last user message (the current tool loop), the only place Qwen's template renders it |
| `tool_calls` | list of `{"id","name","arguments"}`, optional | assistant only. `arguments` is always a JSON object, because the template renders past calls in the trained form only then |
| `tool_call_id` | string | required for `tool` messages: the `id` of the call it answers |

- A bad `role`, a `tool` message without `tool_call_id`, or `arguments` that isn't an object gets `bad_request`. So does a field on a message of a role it isn't for (`reasoning_content` or `tool_calls` outside an `assistant` message, `tool_call_id` outside a `tool` message) when it holds something; null, or an empty value of the field's own type (`""` for `reasoning_content` and `tool_call_id`, `[]` for `tool_calls`), counts as not given. A value of another type gets `bad_request` whatever the role.
- The worker hands the messages to the chat template as they are, only reshaped into the template's `tool_calls` form; it never drops or folds a message. The app converts the transcript before sending it to a model that can't take part of it. Qwen's template uses only the first two system messages; Phi's has no `tool` role, drops empty system messages and has nowhere for reasoning.
- The app keeps the user and assistant turns alternating, which some templates check (Mistral's and Gemma's raise "Conversation roles must alternate"): when no reply goes between two user messages (it failed, and a failed reply isn't sent, or it never came), an assistant message with `content: ""` goes between them. As in Mistral's check, `tool` messages and assistant messages with `tool_calls` don't count as turns.

Events, in order:

| event | fields | meaning |
|---|---|---|
| `prompt_progress` | `done`, `total` | prefill progress in tokens, counting only the part of the prompt that isn't in the prompt cache. It starts at 0 and ends at `done == total`. mlx-lm reports every 2048 tokens |
| `chat_delta` | `channel` (`reasoning` or `answer`), `text` | the reply as it is generated. A channel's texts, joined, are that channel's full text, less the whitespace at its very start and end (models write `\n</think>\n\n` around the switch; whitespace where the other channel cut in is kept). The think markers never appear in it, and neither does tool-call markup outside the reasoning (inside it, markers are plain reasoning text; see Reasoning below) |
| `tool_call` | `call_id`, `name`, `arguments` (object) | a tool call that parsed. `call_id` is unique within the worker session only; the app uses it as the call's `id` and as the result's `tool_call_id`, replaced by a fresh id when the chat already holds that one (a chat outlives worker sessions; the fake engine's ids count from `call_1` in each). The mlx-lm engine's ids are 9 ASCII letters or digits, because Mistral's chat templates refuse any other id in `tool_calls[].id` and `tool_call_id`: the id the model wrote when it has that shape and is new, otherwise a random one, and never one the request's messages already hold. Every id the app makes has that shape too: 9 random ASCII letters or digits that no message of the chat holds |
| `tool_call_error` | `raw`, `reason` | a tool call that didn't parse: `raw` is the model's text from the start marker on, `reason` is the parser's message. The app answers it like a call: it puts a placeholder call on the reply (`generate_image`, `arguments: {}`, an id it makes) and a `tool` message with that id saying why, so the result follows a call, as templates expect (Mistral's count a reply without calls as a turn, and the reply after the result would make a second in a row) |
| `chat_done` | `finish_reason`, `prompt_tokens`, `generation_tokens`, `prompt_tps`, `generation_tps`, `peak_memory` | terminal. The counts are ints. The speeds (tokens per second) and `peak_memory` (GB, `mx.get_peak_memory()`) are numbers, or null when there is nothing to measure |

`finish_reason`:
- `stop`: the model ended its reply.
- `length`: `max_tokens` ran out. A tool call cut off this way is dropped, with no `tool_call_error`; the app shows it as an error with Retry.
- `tool_calls`: the turn ended with a `tool_call` or a `tool_call_error`. The worker stops generating at the end of the first call, so a `chat` carries at most one of them.
- `cancelled`: a `cancel` arrived during the prefill or the reply. The model stays loaded.

**Reasoning.** With `think` on a model that thinks, the prompt already opens the reasoning (Qwen's ends in `<think>\n`), so the reply starts on the `reasoning` channel and moves to `answer` at `</think>`. A `<think>` in the answer moves it back. Tool-call markers inside the reasoning are plain reasoning text. Without thinking, everything is `answer`.

**Tools.** The calls are parsed with the model's own `tokenizer.tool_parser` (Qwen: `qwen3_coder` XML between `<tool_call>` and `</tool_call>`). A parser with no end marker (mlx-lm's `mistral`: `[TOOL_CALLS]` and `""`) keeps the call open to the end of the reply, as mlx-lm does, and it is parsed there (`stop`) or dropped (`length`). A model without tool calling never gets `tools`; the app checks `chat_models[].tools` first.

**Prompt cache.**
- The worker keeps the prompt cache of the last conversation, under its `cache_key`. A request with that key whose prompt tokens start with the cached tokens prefills only the rest; anything else rebuilds the cache.
- The worker snapshots it at the end of the last user message, before the assistant turns after it and the generation prompt, as mlx-lm's server does (Qwen3.5's cache can't be trimmed, so it is copied there). Qwen's template renders reasoning only for the assistant turns after the last user message, so a tool loop's turns are drawn without it once the next user message comes. A request that ends in a tool result therefore reuses the user turn's snapshot and keeps it, and the next user message still finds it at the start of its prompt.
- A `cancel` during the prefill keeps what was read so far (the conversation's cache and the whole 2048-token chunks of the new part), so the same message sent again prefills only the rest.
- On `unload`, the snapshot and its tokens are saved to `~/Library/Caches/qwartz/prompt-cache/<cache_key>.safetensors`, and the next `chat` with that key after a reload reads them back. Measured: on a 3.8k-token chat the file brings the first token from 4.4 s down to 0.96 s (RECON §17). The file is written as `.<name>.<pid>.partial.safetensors` and renamed; a partial file whose worker died during the save is removed by the next save.

**Context.** A prompt longer than `context_limit` gets `context_full`, and the error carries the counts:

```json
← {"v":1,"id":"3","event":"error","code":"context_full","message":"This chat is longer than the model's context (33012 of 32768 tokens).",
   "prompt_tokens":33012,"limit":32768}
```

The app then leaves out the oldest turns in one chunk, down to about 75% of the cap, and retries once.

### unload, stats, cancel, shutdown (chat)

```json
→ {"v":1,"id":"4","cmd":"unload"}
← {"v":1,"id":"4","event":"unloaded"}
```

- `unloaded` is sent only after the prompt cache is saved and the model's memory is released, so the app can start an image job as soon as it reads it. With no model loaded, `unload` also answers `unloaded`.
- `stats` has the image worker's fields: `model`, `checkpoint`, `mlx_active_gb`, `mlx_cache_gb` and `mlx_peak_gb`. `model` and `checkpoint` are null when nothing is loaded.
- `cancel` with a `chat` as its target ends that chat with `chat_done` and `cancelled`. Cancel is checked on every token and between prefill chunks. A `load` target ends with `cancelled` (`at_step: null`).
- `shutdown` answers `bye`, as for the image worker.

### Fake chat engine (`--engine fake`)

It is deterministic, and the app's tests rely on these rules:
- **Tokens** are the whitespace-separated words of all messages' `content`. More than `context_limit` gets `context_full` with those counts, before any `prompt_progress`.
- **Prefill:** two `prompt_progress` events, half and then all.
- **Reasoning:** with `think`, on a model that thinks (`chat_models[].thinking`), the reasoning "Thinking about it." comes first.
- **Tool calls:** only when `tools` are given and the **last message is a `user` message** (but see `nonstop`):
  - `badcall` in it gives `tool_call_error` with `raw: "<tool_call>oops"` and `reason: "No function provided."`;
  - otherwise `draw` or `image` in it (in any case) gives `tool_call` with `call_id` `"call_<n>"` (counting from 1 in each worker session), `name: "generate_image"` and `arguments: {"prompt": <the message text>}`, with `"count": 2` added when `twice` is in it too;
  - either way the turn ends with `finish_reason: "tool_calls"`. A tool result never triggers another call, so agent tests don't run to the 4-call limit;
  - except with `nonstop` in the last `user` message: then a request whose last message is a `tool` message gets that call again (prompt: the user message), so the app's tests can reach the limit with a model that keeps calling.
- **Answer:** after a `tool` message, "Here is what I made: <the first 60 characters of its content>"; otherwise "You said: <the last user message>".
- **Streaming:** each word is one `chat_delta` (carrying the whitespace before it, so a channel's texts joined are its text), `--fake-step-delay` seconds apart. Cancel is checked between words.
- **Length:** each word, and a tool call, is one generated token. `max_tokens` ends the reply with `length`; a tool call it reaches is dropped, with no `tool_call_error`.
- **Memory:** `load` checks `resident_gb` against a working set of 12.7 GB.

## Errors

```json
← {"v":1,"id":"5","event":"error","code":"bad_request","message":"Qwen-Image-2.1 Turbo: width must be a multiple of 32, got 1000."}
```

`message` is written for the user and can be shown as is. Tracebacks go to stderr. Some codes add fields of their own next to `code` and `message` (`context_full` below); the app ignores the ones it doesn't know.

These codes apply to both workers. The hub helper has its own list ([Hub helper](#hub-helper-one-shot-python--m-qwartzhub), Errors).

| code | meaning |
|---|---|
| `bad_request` | malformed line, missing or invalid parameter, or something the loaded model can't do |
| `unknown_command` | a `cmd` this worker's role doesn't have |
| `busy` | work command sent while other work is running |
| `not_loaded` | `generate` or `edit` with no model loaded; `chat` with no model loaded, or with another model's key |
| `model_missing` | checkpoint not found locally or on Hugging Face; for the chat worker, a built-in chat model that isn't installed |
| `download_failed` | network or Hugging Face error |
| `disk_full` | not enough free space for a download |
| `oom` | an allocation failure the worker caught. If macOS kills the process instead, the app sees the process exit |
| `unsupported` | chat worker: a non-empty `tools` sent for a model without tool calling, or a model folder that needs custom code (`model_file` in `config.json`) |
| `too_big` | chat worker: the model can't fit this Mac's GPU working set, so `load` is refused rather than swapping for minutes |
| `context_full` | chat worker: the prompt is longer than `context_limit`. The event also carries `prompt_tokens` and `limit` (ints) |
| `internal` | anything else |

## Process lifecycle (app side)

The app runs two workers, image and chat, each with its own `WorkerClient`, state, log file (`worker.log` and `chat-worker.log` in `~/Library/Logs/Qwartz`) and Restart. A crash in one doesn't touch the other: a chat worker crash never drops the image queue, and an image worker crash never touches a chat transcript. The app starts the chat worker when the Chat screen first opens, without loading a model. Chat and image generation never use the GPU at the same time: the app holds one lease, and before an image job runs it sends the chat worker `unload` (by default, or whenever the two wouldn't fit) and waits for `unloaded`.

States, for each worker: `stopped`, `starting` (spawned, waiting for `ready`), `idle`, `loading`, `busy`, `crashed`. If the process exits unexpectedly, any in-flight work counts as failed. The app shows the exit status and the tail of stderr, and the user can restart the worker. The model must then be loaded again.

## Hub helper (one-shot, `python -m qwartz.hub`)

```
worker/.venv/bin/python -m qwartz.hub [--fake FIXTURES_DIR] <command> [options]
```

The hub helper feeds the Models screen and the Chat screen's model list. It lists what is installed, searches Hugging Face, inspects a repo, and installs one into the models folder with `hf download`. It is one short-lived process per call, independent of both workers, so it works whether or not they run, and it never imports mlx or mflux.

### Transport and rules

- The app launches it like a worker: the venv's python directly, never a shell or `uv`.
- **stdout:** one JSON object per line, `{"event": …, …}`, `\n`-terminated, flushed per line, written with `ensure_ascii=False`. There is no `v` and no `id`. The helper protects stdout the way the workers do, so only events reach it.
- **stderr:** logs only. The helper never logs its environment, request headers or a token.
- **stdin:** read only by `parse` (the pasted text) and watched only by `install` (EOF pauses it). Other commands ignore it.
- **Exit status:** 0 on success, a paused install included. 1 after an `error` event, which is then the last line. A usage error (an unknown command or option) exits 2 with argparse's message on stderr and no event. Any other exit is a crash.
- **Process group:** run as a program, the helper makes itself a process-group leader at start (`setpgid(0, 0)`). The app stops a run with SIGTERM to that group, then SIGKILL after 3 s, which also reaches `hf`. When a helper dies of a signal on its own (a crash, or a kill from outside the app), the app sends one SIGTERM to its group, so an `hf` left running stops and releases the install lock; no SIGKILL follows, because the group's number could be reused once the group is gone, so `hf` must exit on SIGTERM. It never signals its own process or its own group.
- **Token:** huggingface_hub's own order applies: `HF_TOKEN`, else the token file from `hf auth login`. The app strips `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` and `HUGGING_FACE_API` from the helper's environment and adds back only the Settings token, as `HF_TOKEN`. A token never appears in argv, stdout or stderr.
- **`--fake FIXTURES_DIR`** answers `search`, `inspect` and `whoami` from recorded JSON instead of the network, for tests (`worker/tests/fixtures/hub/`, read by `hub.FixtureBackend`). Fixtures never hold a real name, email or token. `install` reaches a fake `hf` through `QWARTZ_HF_COMMAND` instead (see install).
- **Units:** sizes are bytes (ints). `fit` is `"fits"`, `"tight"` or `"too_big"`:
  - a chat model fits when its weights take at most half the RAM, is tight up to the GPU working set, and is too big beyond it;
  - an image model compares its `peak_gb` with the working set (fits or too big).
- `search` and `inspect` take `--ram-bytes N` and `--working-set-bytes N` for the fit label. The app always passes both: RAM from the system, and the working set from the image worker's `ready`, else 0.74 × RAM. Without them the helper uses the RAM it reads itself and 0.74 × that.

### Errors (hub helper)

```json
{"event":"error","code":"gated","message":"Access denied. This repository requires approval."}
```

| code | meaning |
|---|---|
| `bad_request` | a bad argument, or pasted text that isn't a repo id, a Hugging Face link or an `hf download` line, or that names a dataset or a Space |
| `not_found` | no such repo or revision, or, during an install, no such file (a private repo without access looks the same) |
| `gated` | the repo needs approval, or a token with access (HTTP 401 or 403) |
| `network` | Hugging Face couldn't be reached |
| `disk_full` | not enough free space for an install: the missing bytes plus 2 GiB |
| `already_installed` | the install's final folder already exists |
| `unsupported` | `install` of a repo Qwartz can't run, or of a built-in image model (those go to the Hugging Face cache through the image worker's `download`) |
| `download_failed` | `hf download` failed some other way, a dropped connection or a Hub 5xx included. The staging folder is kept for Resume |
| `internal` | anything else |

### Object shapes

**Classification** (`catalog.classify_repo`), whether and how Qwartz can run a repo:

| field | type | meaning |
|---|---|---|
| `kind` | `chat`, `image`, `unsupported` or `check` | `check`: the search metadata can't settle it, and `inspect` will |
| `reason` | string or null | why it can't run, for `unsupported`, written for the user |
| `notes` | list of strings | caveats that don't block it: "Vision part unused", "Converted at load, untested in Qwartz", "Unquantized", "Image model Qwartz can't identify; after install add a qwartz.toml with base = …" |
| `base` | string or null | chat: the mlx-lm `model_type` (`qwen3_5`). Image: the built-in model it was made from (`z-image-turbo`) |
| `bits` | int or null | quantization bits, when known |
| `builtin` | string or null | the built-in model this repo is: `deepseek-v4-qwen3.5-9b`, `phi-3.5-mini`, `z-image-turbo` and so on |

The rules, first match wins:
1. Any `*.gguf` file, a `gguf` field, the `gguf` tag (the Hub tags every repo holding `.gguf` files; in a search result it is the only sign), or library `gguf`/`ggml`: unsupported, "GGUF needs llama.cpp; Qwartz runs MLX models."
2. Library or tag `mflux`, or mflux's component layout: `transformer/`, `vae/` and `text_encoder/`, each with `.safetensors` shards and the `model.safetensors.index.json` in which mflux records `mflux_version` and `quantization_level` (diffusers' `diffusion_pytorch_model` files don't count): image. The base comes from the name, as for the folder scan (a built-in repo is its own base). A name the scan would call unusable (a ControlNet, a family Qwartz doesn't run yet) makes the repo unsupported, with that problem as the reason; a name that matches nothing leaves an image model with the `qwartz.toml` note.
3. A `config.json` with a non-null `model_file`: unsupported, "It needs its own Python code to run (model_file in config.json), which Qwartz never runs." mlx-lm imports the module it names only with `trust_remote_code`, which Qwartz never turns on, and it checks the key before it looks up `model_type` (`utils.py:458-466`). The chat worker's `load` refuses such a folder (`unsupported`), and the folder scans list it as unusable with this reason when it is a chat folder (a `model_type` mlx-lm runs, or a complete chat record); any other folder is unusable for the usual reason.
4. A `config.json` `model_type` that mlx-lm 0.32.2 implements (directly or through its `MODEL_REMAPPING`), with `model*.safetensors` weights: chat. Then, first match wins again:
   - a top-level `"quantization"` means MLX-quantized, with its `bits`, whatever `quantization_config` says;
   - a `quantization_config.quant_method` that mlx-lm converts at load (awq, gptq, compressed-tensors, mxfp4, mxfp8, fp8, modelopt or bitnet) gets the note "Converted at load, untested in Qwartz";
   - `bitsandbytes` is unsupported, "bitsandbytes is CUDA-only.", and any other method too, "mlx-lm 0.32.2 can't load 'X' quantization.";
   - a `quantization_config` without `quant_method` is mlx-lm's copy of `quantization` (`utils.py:1085`), and the Hub's trimmed config often keeps only that (digiflow's is `{"bits": 4}`): MLX-quantized in a search result. In the repo's own `config.json` (`inspect`, with the file list known) it can't load, since mlx-lm then reads `quant_method` (`utils.py:520-523`): unsupported, "mlx-lm 0.32.2 can't load a quantization_config without a quant_method.";
   - an `hf_quant_config.json` in the file list is where ModelOpt keeps its settings (`utils.py:481-487`): "Converted at load, untested in Qwartz";
   - no quantization in the config but `U32` in the Hub's per-dtype counts: MLX-quantized (MLX packs quantized weights into uint32; Phi's trimmed config has no quantization at all);
   - no quantization (bf16 or fp16) gets "Unquantized", and usually a `too_big` fit.
   
   A `quantization_config` inside `text_config` counts as the top-level one, as mlx-lm reads it (`utils.py:476-479`). MLX-quantized bits the config doesn't give come from a `<n>bit` in the repo name.
   
   Separately, a `vision_tower` in the weights or a `*ForConditionalGeneration` architecture adds the note "Vision part unused".
5. A `model_type` mlx-lm doesn't implement: unsupported, "mlx-lm 0.32.2 doesn't support model type 'X'."
6. Only `.bin`, `.pth` or `.pt` weights (no `.safetensors` at all): unsupported, "PyTorch-only weights."
7. A `model_type` mlx-lm implements, with the file list known but no `model*.safetensors` at the top of the repo (older layouts such as `weights.00.safetensors` or `consolidated.safetensors`, or adapters only): unsupported, "No model*.safetensors weights; mlx-lm 0.32.2 can't load this layout." mlx-lm loads only `model*.safetensors` (`utils.py:449`).
8. Anything else: `check` while the file list or `config.json` is unknown (a search result), else unsupported, "Qwartz can't tell how to run this repo: it has neither mflux's layout nor a config.json model_type."

In a search result, which has no file list, rule 4 takes any safetensors weights (the Hub's `safetensors` field, or the `safetensors` tag) for `model*.safetensors`; `inspect` applies it exactly. So every repo gets a kind. Without `config.json` in a known file list, the config's absence is known too, so rule 8 gives unsupported rather than `check`.

**Result**, one per search hit:

| field | type | meaning |
|---|---|---|
| `repo` | string | `org/name` |
| `downloads`, `likes` | int or null | |
| `last_modified` | string or null | ISO 8601 |
| `library` | string or null | as the Hub reports it, which is unreliable (some MLX repos say `transformers`) |
| `pipeline_tag` | string or null | |
| `gated` | `"auto"`, `"manual"` or null | null when the repo isn't gated. The Hub says `false` then; the helper turns that into null, so the field has one type |
| `params` | int or null | the Hub's safetensors parameter count (for MLX-quantized repos it counts unpacked parameters) |
| `bytes` | int or null | an estimate of the weights' size from the Hub's per-dtype counts (`safetensors.parameters`, RECON §17): `U32` × (bits / 8 + 4 / group size), plus `BF16` and `F16` × 2, plus `F32` × 4. The bits and group size come from the config's `quantization` or `quantization_config`; without bits there, from a `<n>bit` in the repo name; the group size defaults to 64, mlx-lm's. Null when there are no counts, when `U32` appears with the bits unknown, or when any other dtype appears |
| `fit` | string or null | chat (and `check`): from `bytes`, null when `bytes` is. Image: from the base's `peak_gb`, null when the base is unknown. Unsupported: null |
| `classification` | Classification | preliminary |

**Inspection**:

| field | type | meaning |
|---|---|---|
| `repo` | string | |
| `sha` | string | the full commit sha the revision resolved to |
| `classification` | Classification | definitive |
| `files` | list of `{"path","size"}` | what `install` would fetch, after the patterns and the `*.py` exclusion |
| `total_bytes` | int | their sum |
| `folder_name` | string | the folder it would install to (see install) |
| `fit` | string or null | for this Mac. A chat model: from the weights' exact size (the `.safetensors` files in `files`). An image model: from its base's `peak_gb`, null when the base is unknown. Unsupported: null |
| `license` | string or null | from the model card |
| `gated` | `"auto"`, `"manual"` or null | as in Result |
| `command` | string | the exact `hf download` line, with the final folder (see install) |

**Installed**, one per entry of the models folder (hidden entries and files skipped):

| field | type | meaning |
|---|---|---|
| `name` | string | the folder's (or link's) name |
| `path` | string | the entry in the models folder, not resolved through a symlink |
| `kind` | `image`, `chat` or `unknown` | |
| `usable` | bool | |
| `problem` | string or null | why it can't be used, as in [models](#models) (Completeness included) |
| `size_bytes` | int | the size of its files, through a symlink, hidden entries such as `.cache` left out |
| `symlink` | bool | |
| `installed_by_qwartz` | bool | it holds a `.qwartz-install.json` whose `status` is `complete` |
| `repo`, `sha` | string or null | from the record, or from the built-in it was matched to |
| `builtin` | string or null | the built-in model this folder is |
| `label` | string | the built-in's label, a `qwartz.toml` label, else the name |

**Paused**, one per `.installing-*` folder:

| field | type | meaning |
|---|---|---|
| `name` | string | the final name, without `.installing-` |
| `path` | string | the staging folder |
| `repo`, `sha` | string or null | from its record. Null when the record is missing or unreadable; then it can only be discarded |
| `done_bytes` | int | the planned files already present at their full size (what Resume keeps) |
| `total_bytes` | int | all planned files |
| `pid_alive` | bool | the staging folder's install lock is held (see install, "The install lock"): a helper from that attempt, or an `hf` that outlived it, is still writing. The record's `pid` isn't consulted, since pids are reused |

**BuiltinImage**, one per built-in image model: `key`, `label`, `repo` (its default checkpoint), `bytes`, and `cached` (complete in the Hugging Face cache, by the worker's manifest, `downloads.is_complete`).

**ChatEntry**, one per chat model (`registry.ChatModelSpec.to_json()`, plus `installed`):

| field | type | meaning |
|---|---|---|
| `key` | string | `deepseek-v4-qwen3.5-9b`, `phi-3.5-mini` or `custom:<folder name>` |
| `label` | string | the built-in's; for a custom folder, its `qwartz.toml` `label`, else the folder name (as `installed` labels it) |
| `repo`, `revision` | string or null | the pinned repo and sha for built-ins; null for custom folders |
| `bytes` | int | the download size for built-ins (what `install` fetches: every file at the pinned commit but `*.py`); the size of the top-level `model*.safetensors` files for custom folders |
| `folder_name` | string | the folder it installs to, or is in |
| `thinking`, `tools` | bool | whether it has a reasoning mode and tool calling. For a custom folder: `thinking` when a chat template contains `<think>`, read where transformers finds templates: `chat_template.jinja`, `additional_chat_templates/*.jinja`, and the `chat_template` of `tokenizer_config.json` or `chat_template.json` (text, or a list of named templates). `tools` when mlx-lm 0.32.2 gives the tokenizer a tool parser, since the chat worker refuses `tools` otherwise ([chat](#chat)): a `tool_parser_type` in `tokenizer_config.json`, else one its model type's module names (`muse_spark`), else the markers `_infer_tool_parser` finds a parser by, in the chat template when that is one text (`chat_template.jinja`, else `tokenizer_config.json`'s text; named templates are a dict it doesn't read) or in the vocabulary (`registry.TOOL_TEMPLATE_MARKERS`, `TOOL_VOCAB_MARKERS`). A template that only mentions `tools` (Llama 3.x) gets none |
| `context_limit`, `max_tokens` | int | the default caps on prompt and reply tokens. Custom folders: 8192, or the config's `max_position_embeddings` (top level or `text_config`) when that is smaller; and 2048 |
| `sampling_think` | Sampling or null | defaults with thinking on; null for a model without thinking. Custom folders with thinking: as `sampling_plain` |
| `sampling_plain` | Sampling | defaults with thinking off. Custom folders: temperature 0.7, top_p 0.9, the rest null |
| `resident_gb` | number | memory once loaded, in GB: weights plus the context at its cap for built-ins, weights plus 0.5 for custom folders |
| `role` | `"quality"`, `"fast"` or null | for the two built-ins |
| `custom` | bool | |
| `path` | string or null | its folder when installed |
| `installed` | bool | a complete folder for it is in the models folder |

A **Sampling** object has `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty` and `repetition_penalty`, each a number or null (unset).

### scan

```
python -m qwartz.hub scan --models-dir D
```

```json
{"event":"scan",
 "installed":[{"name":"DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit","path":"/Users/me/.config/qwartz/models/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit",
               "kind":"chat","usable":true,"problem":null,"size_bytes":5975597502,"symlink":false,"installed_by_qwartz":true,
               "repo":"digiflow/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit","sha":"6471ad9cbc5f4de34601d52380bfc0fabdfffc7f",
               "builtin":"deepseek-v4-qwen3.5-9b","label":"DeepSeek-V4 Qwen3.5 9B"},
              {"name":"Qwen-Image-2.1-Heretic-mlx-4bit","path":"/Users/me/.config/qwartz/models/Qwen-Image-2.1-Heretic-mlx-4bit",
               "kind":"image","usable":true,"problem":null,"size_bytes":…,"symlink":true,"installed_by_qwartz":false,
               "repo":null,"sha":null,"builtin":null,"label":"Qwen-Image-2.1-Heretic-mlx-4bit"}],
 "paused":[{"name":"phi_3_5_mini_instruct_4bit","path":"/Users/me/.config/qwartz/models/.installing-phi_3_5_mini_instruct_4bit",
            "repo":"tbhrc/phi_3_5_mini_instruct_4bit","sha":"ba906a71b6d19447f5fc3c9bfcf115ba2e0f6fe6",
            "done_bytes":2387626,"total_bytes":2152083759,"pid_alive":false}],
 "builtin_image":[{"key":"z-image-turbo","label":"Z-Image Turbo","repo":"mflux-community/z-image-turbo-mflux-q4","bytes":5902988435,"cached":true},…],
 "chat_models":[{"key":"deepseek-v4-qwen3.5-9b",…,"installed":true,"path":"/Users/me/.config/qwartz/models/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit"},
                {"key":"phi-3.5-mini",…,"installed":false,"path":null}],
 "chat_unusable":[]}
```

- No network, and no mlx or mflux import. Without `--models-dir`, the helper scans the workers' default folder (as in inspect).
- `chat_models` always starts with the two built-in chat models, installed or not, followed by every usable custom chat folder (`registry.scan_chat`).
- A built-in chat model counts as installed when a complete folder for its repo is in the models folder. That is a folder whose complete record names the repo (compared without case), or else, for a folder without a complete record, one named `folder_name` whose `config.json` was downloaded at the pinned sha: the first line of `.cache/huggingface/download/config.json.metadata`, where `hf download --local-dir` writes the commit (it never writes the repo id). A record that names another repo settles it: that folder isn't the built-in. When several complete folders hold the same built-in, one found by its record wins, then the first by name; the others aren't listed again.
- `chat_unusable` lists the chat folders that can't load, as `{"name","path","problem"}`: an incomplete download (Completeness), no `model*.safetensors` at the top, or a `config.json` with a non-null `model_file` ("It needs its own Python code to run (model_file in config.json), which Qwartz never runs.", Classification rule 3; the chat worker's `load` of it is still `unsupported`). They also appear in `installed` with `usable: false`.

### search

```
python -m qwartz.hub search --query Q [--kind any|chat|image] [--sort downloads|likes|updated|trending] [--limit N]
                                      [--ram-bytes N] [--working-set-bytes N]
```

```json
{"event":"result","repo":"digiflow/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit","downloads":6850,"likes":…,"last_modified":"…",
 "library":"mlx","pipeline_tag":"text-generation","gated":null,"params":9409813744,"bytes":5950061024,"fit":"fits",
 "classification":{"kind":"chat","reason":null,"notes":["Vision part unused"],"base":"qwen3_5","bits":4,"builtin":"deepseek-v4-qwen3.5-9b"}}
{"event":"done","count":1}
```

- One Hub call: `list_models(search=Q, filter="mlx", sort=…, limit=…, expand=[downloads, likes, lastModified, library_name, pipeline_tag, tags, gated, safetensors, config])`. It uses no pipeline filter, because `text-generation` hides the Qwen3.5 repos (tagged `image-text-to-text`). mflux repos are tagged `mlx` too, so one call covers both kinds.
- The defaults are `--kind any`, `--sort downloads` and `--limit 30`, and `--limit` is 1 … 100. `updated` sorts by last modified.
- The classification is preliminary: the list call has no file sizes, so anything it can't settle is `check`.
- `--kind chat` leaves out `image` and `unsupported` results; `--kind image` leaves out `chat` and `unsupported`. `any` keeps everything; the app hides `unsupported` itself while "Only what Qwartz can run" is on.

### inspect

```
python -m qwartz.hub inspect --repo R [--revision REV] [--include P]… [--exclude P]… [--models-dir D]
                                      [--ram-bytes N] [--working-set-bytes N]
```

```json
{"event":"inspection","repo":"digiflow/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit","sha":"6471ad9cbc5f4de34601d52380bfc0fabdfffc7f",
 "classification":{"kind":"chat","reason":null,"notes":["Vision part unused"],"base":"qwen3_5","bits":4,"builtin":"deepseek-v4-qwen3.5-9b"},
 "files":[{"path":"config.json","size":3874},…],"total_bytes":5975599072,
 "folder_name":"DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit","fit":"fits","license":"apache-2.0","gated":null,
 "command":"hf download digiflow/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit --revision 6471ad9cbc5f4de34601d52380bfc0fabdfffc7f --exclude '*.py' --local-dir '/Users/me/.config/qwartz/models/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit'"}
```

- `--revision` is a branch, tag or commit, `main` by default.
- It makes one tree call (`/api/models/R/tree/<sha>?recursive=true`, which gives exact sizes and paginates) and fetches `config.json`, plus `model.safetensors.index.json` when there is one. These are small JSON files only (5 MiB at most), never written into the Hugging Face cache.
- `--include` keeps only the files that match one of its globs; `--exclude` drops matches; `*.py` is always dropped, because mlx-lm never runs it. The globs are `hf download`'s own (huggingface_hub `filter_repo_objects`: `*` crosses folders, and a trailing `/` means the whole folder).
- The classification is of `files`, what install would fetch: patterns that leave out `config.json` or the weights make the repo `unsupported`, as the folder would be.
- A gated repo whose `config.json` this account can't read gets the `gated` error, not an inspection.
- A folder of the repo's name that holds another repo, or a paused `.installing-<name>` that isn't this repo's, makes `folder_name` `<name>--<author>` (see install, Arguments).
- `--models-dir` decides `folder_name` and the command's folder. Without it, the helper uses the workers' default (`$XDG_CONFIG_HOME/qwartz/models`, else `~/.config/qwartz/models`).

### install

```
python -m qwartz.hub install --repo R --revision SHA --models-dir D [--name N] [--include P]… [--exclude P]…
```

```json
{"event":"plan","repo":"tbhrc/phi_3_5_mini_instruct_4bit","sha":"ba906a71b6d19447f5fc3c9bfcf115ba2e0f6fe6","name":"phi_3_5_mini_instruct_4bit",
 "path":"/Users/me/.config/qwartz/models/phi_3_5_mini_instruct_4bit","staging":"/Users/me/.config/qwartz/models/.installing-phi_3_5_mini_instruct_4bit",
 "files":[{"path":"config.json","size":4149},…],"total_bytes":2152083759,"missing_bytes":2152083759,"command":"hf download tbhrc/phi_3_5_mini_instruct_4bit …"}
{"event":"progress","done":104857600,"total":2152083759,"bytes_per_s":38200000.0}
…
{"event":"installed","path":"/Users/me/.config/qwartz/models/phi_3_5_mini_instruct_4bit","name":"phi_3_5_mini_instruct_4bit","bytes":2152083759}
```

or, when paused (exit 0):

```json
{"event":"paused","done":2387626,"total":2152083759}
```

- **Arguments.** `--repo`, `--revision` and `--models-dir` are required. `--revision` must be the full 40-character commit sha from `inspect`; anything else gets `bad_request`. `--name` defaults to the repo's name. The name becomes `<name>--<author>` if it is taken by **another** repo: a folder of that name holds another repo (by its record, or, without one, by a `.cache/huggingface` commit that isn't this sha), or, when there is no such folder, `.installing-<name>` isn't a paused install of this repo (its record names another repo, or is missing or unreadable, or it isn't a folder). A paused install of this repo keeps the name, whatever its sha and patterns, so that Resume finds it (see Order 3). "This repo" is the Hub's id for it or the id the call gave, so a Resume with the record's old id after the repo was renamed on the Hub (the Hub redirects it) resumes the paused folder, and the record takes the new id. A `--name` that isn't a plain folder name (empty, with a `/`, or starting with a dot) and a pattern that is empty or starts with `-` get `bad_request`.
- **The command that runs** is `<venv python> -m huggingface_hub.cli.hf download R --revision SHA [--include 'P']… [--exclude 'P']… --exclude '*.py' --local-dir '<D>/.installing-<name>' --format json`. `plan.command` and `inspect`'s `command` show the same line with `hf` for the interpreter, the final folder for the staging folder, and no `--format json`. Patterns and the folder are always single-quoted (POSIX shell quoting). `QWARTZ_HF_COMMAND` (a JSON list, tests only) replaces `<venv python> -m huggingface_hub.cli.hf`. `hf` runs in the helper's process group, with `/` as its working directory (so `-m` can't import a module from wherever the helper was started), and its stdin is `/dev/null`.
- **The child's environment** is the helper's own plus `TQDM_POSITION=-1` (byte progress bars on a pipe), `HF_HUB_DISABLE_PROGRESS_BARS=0` and `HF_HUB_DISABLE_UPDATE_CHECK=1`, without `AI_AGENT`, `AGENT`, `CLAUDECODE` and `CLAUDE_CODE` (agent detection, RECON §17). Pinned to a full sha, `hf` writes nothing into the Hugging Face cache.
- **The install lock.** `.qwartz-install.lock`, at the top of the staging folder, tells a running attempt from a dead one. The record's `pid` can't: a paused folder can wait through reboots, pids are reused, and on macOS every app launchd starts leads its own process group, so signalling a stale pid could stop an unrelated app.
  - The helper takes an exclusive `flock` on the lock file before it changes anything else in the staging folder, then at once truncates it and writes its pid (decimal, then `\n`). It holds the lock until it exits. `hf` inherits the descriptor (`pass_fds`), so the lock stays held while either of them runs, including an `hf` that outlived a SIGKILLed helper (while the app runs it stops such an `hf` at once, see "Process group"; one can outlive the app too). A helper that exits on its own (installed, paused or an error) empties the file while it still holds the lock, once its `hf` has exited, so a released lock never shows a stale pid; only a helper killed outright leaves its pid there.
  - **Live** means the lock file exists and a non-blocking shared `flock` on it fails (`catalog.lock_held`). The holder's lock is exclusive, so this fails exactly while it runs, and two probes at once don't collide. `scan`'s `pid_alive` is this test.
  - **Stopping a live attempt** (the helper on Resume, the app on Discard). First try to take the lock again for 0.2 s: a `scan` probe holds its shared lock only for an instant, and a new holder takes the lock an instant before it writes its pid over the old one, so neither may get the pid in the file signalled. If the lock is still held, read the pid P from the lock file; while it is empty, the holder has only just taken the lock, so read again for up to 1 s. Never signal the caller itself or the caller's own process group. If P leads its process group (`getpgid(P) == P`), or no process P exists (its group can live on in an `hf` that outlived it, and a pid isn't reused while a group of that number exists), send SIGTERM to group P with `killpg`, ignoring `ESRCH`. Otherwise send it to P alone. The attempt has stopped once the lock can be taken. If it can't be within 3 s, send SIGKILL the same way and wait up to 2 s more. If the lock is still held, or the file never shows a pid, the result is `internal`: "An earlier install of <name> is still running and couldn't be stopped."
  - After the final rename, the helper deletes the lock file from the final folder. A paused or failed attempt leaves it in the staging folder, unlocked and empty.
- **Order:**
  1. The repo is classified from its tree and `config.json`, as the files the patterns select (on a resume, the record's; see 3). A repo that is `unsupported` (or that the classifier can't settle), a built-in image model, or one that holds a file where Qwartz or `hf` keeps its own (a top-level name that starts with `.qwartz-`, such as `.qwartz-install.json` and `.qwartz-install.lock`, or anything under `.cache/`) gets `unsupported`. The match ignores case and Unicode normalization (the names are compared NFD-normalized and case-folded), as macOS's volumes do, so `.Qwartz-Install.lock` and `.Cache/…` are refused too.
  2. If the final folder exists, the result is `already_installed`.
  3. If the staging folder exists, its record names this repo, since one of another repo (or one without a readable record) has already moved the install to `<name>--<author>` (see Arguments). It must also be for the same sha: a paused install of this repo at another commit, or one whose `include` and `exclude` are unreadable, gets `bad_request` ("Another install is paused in .installing-<name>; resume or discard it first."). **Resume keeps the record's patterns**: a call without `--include` or `--exclude` fetches what the record's `include` and `exclude` select (the app's Resume passes only `repo`, `sha` and `name` from `scan`'s Paused), and the record keeps them. A call whose patterns aren't the record's (each list compared as a set) gets `bad_request` ("The install paused in .installing-<name> was started with other --include or --exclude patterns; resume it without patterns, or discard it first."). Then the helper takes the install lock, first stopping a live attempt (above), so two `hf` never share a folder.
  4. The volume holding `D` needs the missing bytes plus 2 GiB free; otherwise the result is `disk_full`, and nothing has been started or downloaded.
  5. A new staging folder is created and its lock taken. Every `*.incomplete` under its `.cache/huggingface/download/` is deleted: none can belong to a live download while this helper holds the lock, and `hf` never sweeps the ones a killed attempt left (RECON §17). Then the record is written (`status: "installing"`, this helper's pid), `plan` is sent, and `hf` starts.
- **Progress.** `done` follows the bytes `hf` has **received from the network**: its transfer bar on stderr (`Downloading bytes: █████     |  305MB, 18.5MB/s`, several times a second), plus the planned files that were already in place, since `hf` counts only what it fetches in this run. It is never less than the bytes in the staging folder (finished files plus `*.incomplete`, without other `.cache` files), nor than what was in place plus `hf`'s reconstruction bar (`Reconstructing (incomplete total...): … 268MB /  600MB`, the bytes written to disk). Those two move only when xet flushes, tens of seconds apart, so they can't carry the progress alone (RECON §17). xet compresses, so the transfer count falls behind the files' bytes by a share of every byte fetched (586 MB for a 600 MB file), a gap that grows for the whole run and never closes. So the helper adds the most the staging folder has been ahead of the transfer count: an offset that only rises and never passes the bytes really received (up to the count's rounding). Without it, every flush would put `done` ahead and hold it until the count made up the whole gap. The count has three significant digits, so past 10 GB transferred it moves in 100 MB steps, and `done` with it between flushes (more than 10 s a step below 10 MB/s). `done` never goes down and never passes `total`, which is `total_bytes`. The event comes at most every 0.25 s: the first as `hf` starts (`done` is what was already in place), then whenever `done` moves, at least every second while `hf` runs (so `bytes_per_s` falls when nothing moves), and the last, just before `installed`, with `done == total`. `bytes_per_s` is the transfer bar's rate over the last 5 s (`done`'s rate while `hf` shows no transfer bar).
- **Completion.** When `hf` exits 0, the helper deletes every `*.incomplete` still under `.cache/huggingface/download/` (none is live once `hf` has exited), then checks that every planned file is present at its tree size. If so, the record becomes `complete` (with `finished`), the staging folder is renamed to `<D>/<name>`, and `installed` is sent. `hf` exiting 0 with files missing or the wrong size gets `download_failed`.
- **Failure.** If `hf` exits non-zero, its last `Error: …` line on stderr becomes the message. The code is `gated` if the line says "Access denied" (the message then adds a link to the repo page), `not_found` if it is one of hf's lines for a repo, revision or file the Hub doesn't have ("Repository '…' not found." or "Repository not found.", with `Model`, `Dataset` or `Space` in place of `Repository` too; "Revision not found in …"; "File not found in …"), and `download_failed` otherwise, with "Resume to try again; finished files are kept." after it. That includes "Local entry not found. <cause>", which hf prints when a file's check fails from a connection error, a timeout or a Hub 5xx: the repo is there, and Resume can finish the install. Without an `Error:` line (a traceback), the last line of stderr is the message, with `download_failed`; so is an `hf` killed by a signal the helper didn't ask for. The `*.incomplete` files are deleted (none is live once `hf` has exited), the rest of the staging folder is kept, and the helper exits 1.
- **Pause.** SIGTERM (or SIGINT, a Ctrl-C) to the helper pauses the install, and so does **EOF on its stdin** when stdin is a pipe or a socket (`S_ISFIFO` or `S_ISSOCK` on fd 0). The app always passes a pipe and keeps it open for the whole install, so the helper pauses when the app quits or dies. With `/dev/null`, a file or a terminal as stdin (a run by hand), the helper doesn't watch stdin, and only a signal pauses it. The app's SIGTERM to the group reaches `hf` too, which may exit first; an `hf` that exits non-zero once a pause is asked for, or dies of a signal with the pause asked for within 1 s, counts as paused, not failed. A pause asked for before a new staging folder exists sends `paused` with `done` 0 and leaves nothing behind; one that comes once `hf` has exited 0 lets the install complete (the helper looks at `hf` before it looks for a pause). The helper then:
  1. stops `hf` (SIGTERM, then SIGKILL after 3 s) and waits for it to exit;
  2. deletes every `*.incomplete` under `.cache/huggingface/download/` (none is live now) and keeps the finished files, the record and the lock file (emptied). `hf` skips finished files, so Resume fetches only what is missing; a file that was still downloading starts over, because huggingface_hub never resumes a partial file (RECON §17);
  3. sends `paused` with `done` (the bytes of finished files) and `total`, and exits 0.
- **The install record**, `.qwartz-install.json` at the top of the staging and then the final folder:

  ```json
  {"status":"installing","repo":"tbhrc/phi_3_5_mini_instruct_4bit","sha":"ba906a71b6d19447f5fc3c9bfcf115ba2e0f6fe6","kind":"chat","base":"phi3",
   "include":[],"exclude":[],"files":{"config.json":4149,"model.safetensors":2149696133,…},"pid":4321,
   "started":"2026-12-13T10:00:00Z","finished":null}
  ```

  `files` maps each planned path to its size. `status` becomes `"complete"` and `finished` a time when the install completes. A complete record decides the folder's kind and base in every scan. `pid` is for logs only: whether an attempt still runs is decided by the install lock.
- **What the app may delete.** It moves to the Trash only an `installed` entry with `installed_by_qwartz: true` and `symlink: false`, after a confirmation that names it and its size, and a paused install's staging folder (Discard), after stopping a live attempt by the rule in "The install lock" (with the record's `pid` alone it could signal an unrelated app). It never changes the user's own folders or links.

### whoami

```
python -m qwartz.hub whoami
```

```json
{"event":"whoami","user":"someone","source":"login"}
```

- `source` is `"settings"` when `HF_TOKEN` is set in the helper's environment, which the app does only from Settings. It is `"login"` when huggingface_hub finds the `hf auth login` token file, and `"none"` otherwise, with `user` null.
- `user` is the account name only, never an email or the token. A token the Hub rejects gives `user: null` with its `source`. No connection gives `network`.

### parse

```
python -m qwartz.hub parse < TEXT
```

```json
{"event":"parsed","repo":"a/b","revision":"abc","include":["*.json"],"exclude":["*.md"],"ignored":["--local-dir ~/x","--quiet"]}
```

- **The text comes on stdin** (UTF-8, read to EOF), never in argv, so a token pasted along with a command (`--token hf_…`, `--token=hf_…`, `HF_TOKEN=hf_… hf download a/b`) never shows in `ps`. The app writes the text and closes stdin; it doesn't need to edit it first.
- The text is one line; lines continued with a trailing backslash count as one. It is split with shell rules. Leading `NAME=value` words (environment assignments) go to `ignored`. It may then be:
  - a repo id `org/name`;
  - a link, `https://huggingface.co/org/name/…` or `hf.co/…`, where the path after `org/name` is ignored;
  - an `hf download …` or `huggingface-cli download …` line.
- From a line, `--revision`, `--include` and `--exclude` (repeatable, with `=` or a space) are honoured. File names after the repo become `include` patterns. A value of these, or a file name, that starts with `-` gets `bad_request` (`hf` takes `--revision=-x` and `--include --quiet` as values, but passed on to `inspect` they would read as options).
- Qwartz installs models only. `--repo-type model` (or its alias `--type model`) is accepted. `--repo-type dataset` or `space` (with `=` or a space, and the same with `--type`), and a link under `/datasets/` or `/spaces/`, get `bad_request`: "Qwartz installs models; this is a dataset." ("… a Space.").
- Every other flag goes to `ignored`, with its value when it takes one. `--local-dir` is one: Qwartz installs into the models folder.
- **Tokens are never echoed.** In `ignored`, these show as `***`: the value of `--token` (`--token ***`, `--token=***`), the value of an `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` or `HUGGING_FACE_API` assignment (`HF_TOKEN=***`), and any word that looks like a token (`hf_` followed by 30 or more letters and digits).
- Anything else gets `bad_request`: "Paste a repo id like org/name, a Hugging Face link, or an hf download line."
