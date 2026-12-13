# Worker protocol (v1)

This file is the **single source of truth** for the app↔worker protocol. Change it first, then `worker/src/qwartz/protocol.py` (and `server.py`) and the Swift `WorkerClient`. The worker's tests (`worker/tests/`) exercise every rule below with the fake engine.

## Transport

- The app launches `worker/.venv/bin/python -m qwartz [--engine mflux|fake]` directly, with no shell and no `uv`. `--engine fake` speaks the same protocol but draws placeholder images (`--fake-step-delay SECONDS`, default 0.05).
- **stdin:** requests. **stdout:** events. Both are JSON Lines: one UTF-8 JSON object per line, `\n`-terminated. The worker flushes after every event.
- Split lines on the `\n` byte only. The worker writes non-ASCII text unescaped (`ensure_ascii=False`), so a string can contain U+2028, U+2029 or U+0085, which line APIs such as Swift's `AsyncLineSequence` treat as line breaks.
- **stderr:** human-readable logs only (Python logging, tqdm bars, `print`, tracebacks). The app writes it to a rolling log file and never parses it.
- At startup the worker duplicates fd 1 for the protocol, points fd 1 at stderr, and sets `sys.stdout = sys.stderr`. Anything else that writes to stdout ends up in the log.

## Envelope

Every message has `"v": 1`.

- A request has `"id"` (a non-empty string, chosen by the app and unique per worker session) and `"cmd"`. Every other key is a parameter. JSON `null` means "not given".
- An event has `"event"` and `"id"`: the id of the request it answers, or `null` for unsolicited events (`stats` after work) and for errors about lines that had no usable id.
- The app must ignore unknown event types and fields. The worker ignores unknown request fields.
- Paths are absolute POSIX paths. The app chooses every output path, and the worker creates missing parent folders.

## Concurrency

| Kind | Commands | Behaviour |
|---|---|---|
| Immediate | `hello`, `models`, `stats`, `cancel` | Answered at once by the reader thread, even while work runs. `models` scans the custom models folder on a thread of its own, so an immediate command sent after it may be answered first; match answers by `id`. |
| Work | `download`, `load`, `unload`, `generate`, `edit` | One at a time. A work command sent while another is accepted and unfinished gets `error` with code `busy`. The **app owns the queue.** |
| Shutdown | `shutdown` | Cancels the running work, waits for it to end, then answers `bye` and exits with code 0. |

- Every `generate` and `edit` ends with exactly one terminal event: `done`, `cancelled` or `error`. `download` ends with `downloaded`, `cancelled` or `error`; `load` with `loaded`, `cancelled` or `error`; `unload` with `unloaded` or `error`.
- After every `load`, `unload`, `generate` and `edit`, whether it succeeded or not, the worker sends an unsolicited `stats` event.
- The worker accepts the next work command **before** it sends a terminal event, so the app can send its next job as soon as it reads one. (The unsolicited `stats` may then arrive after the next job's first events.)
- If stdin closes, the worker cancels any running work and exits with code 0.

## Commands

### hello, then ready

```json
→ {"v":1,"id":"1","cmd":"hello"}
← {"v":1,"id":"1","event":"ready","protocol":1,"pid":4242,"families":["qwen21","z_image"],
   "engine":"mflux","mflux":"0.24.0","mlx":"0.32.5","python":"3.13.18","chip":"Apple M5","ram_gb":16,"gpu_working_set_gb":12.7,
   "models_dir":"/Users/me/.config/qwartz/models"}
```

`engine` is `"mflux"` or `"fake"`. With the fake engine, `mflux` and `mlx` are null. `models_dir` is the custom models folder the worker scans (see `models`), or null when it scans none. The worker gets it from `--models-dir PATH`; run by hand without that flag, it uses `$XDG_CONFIG_HOME/qwartz/models`, else `~/.config/qwartz/models`.

### models

```json
→ {"v":1,"id":"2","cmd":"models"}
← {"v":1,"id":"2","event":"models","models":[
    {"key":"z-image-turbo","family":"z_image","label":"Z-Image Turbo","default_steps":9,"min_steps":1,
     "guidance":false,"guidance_range":null,"modes":["img2img","txt2img"],"size_multiple":16,
     "min_size":128,"max_size":2048,"max_references":0,"rgba":false,
     "checkpoints":[{"repo":"mflux-community/z-image-turbo-mflux-q4","revision":"f427e257…","bits":4,"bytes":5902988435,"cached":false}],
     "custom":false,"base":null},
    {"key":"custom:Qwen-Image-2.1-Heretic-mlx-4bit","family":"qwen21","label":"Qwen-Image-2.1-Heretic-mlx-4bit","default_steps":40,…,
     "checkpoints":[{"repo":"/Users/me/models/Qwen-Image-2.1-Heretic-mlx-4bit","revision":null,"bits":4,"bytes":10282147581,"cached":true}],
     "custom":true,"base":"qwen-image-2.1"},
    …],
   "unusable":[{"name":"my-flux-finetune","path":"/Users/me/.config/qwartz/models/my-flux-finetune",
                "problem":"Based on FLUX, which Qwartz doesn't support yet."}]}
```

- `modes` is a subset of `txt2img`, `img2img` (generate with `init_image`), `edit` and `mask` (edit with `mask_path` or `auto_mask`).
- `guidance: false` means the model runs without CFG. The app must then send `guidance: null` and no negative prompt.
- The first checkpoint is the default. `cached` says whether its weights are complete on disk.
- **Custom models** come from the folder in `ready.models_dir`, scanned again on every `models` request. Each folder in it, or symlink to a folder, is one candidate; hidden entries and files are ignored. A usable one is listed with key `custom:<folder name>`, `custom: true`, `base` (the built-in model it was made from) and that model's rules (sizes, steps, guidance, modes). Its one checkpoint is its own folder (resolved through symlinks), with `bits` from the saved quantization and `bytes` the size of its `.safetensors` files. Built-in models have `custom: false` and `base: null`.
- How the base is found, first match wins: `qwartz.toml` in the folder (`base = "<registry key>"`, optional `label = "…"`); `mflux_model.json` (`base_model`, else `model_name` when it is a registry key or one of its aliases, compared without case and with spaces or underscores read as hyphens); then the folder name (a ControlNet name is unusable before this search), searched for mflux's names for each model (`qwen-image-2.1-turbo`, `qwen-image-2.1`, `z-image-turbo` and their aliases; turbo names win).
- A candidate that can't run is listed in `unusable` with a `problem` written for the user: base unknown, a family Qwartz doesn't run yet (including ControlNet variants: "ControlNet" in the entry's name or, for a symlink, its target's name, however it's spelled; or an `mflux_model.json` whose `model_name` isn't a model Qwartz knows, in any of its spellings), missing weights (`transformer`, `vae` or `text_encoder` without `.safetensors`), a bad `qwartz.toml`, or a symlink to a missing folder. `unusable` is `[]` when there is nothing to report, including when the folder doesn't exist.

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

## Errors

```json
← {"v":1,"id":"5","event":"error","code":"bad_request","message":"Qwen-Image-2.1 Turbo: width must be a multiple of 32, got 1000."}
```

`message` is written for the user and can be shown as is. Tracebacks go to stderr.

| code | meaning |
|---|---|
| `bad_request` | malformed line, missing or invalid parameter, or something the loaded model can't do |
| `unknown_command` | unrecognised `cmd` |
| `busy` | work command sent while other work is running |
| `not_loaded` | `generate` or `edit` with no model loaded |
| `model_missing` | checkpoint not found locally or on Hugging Face |
| `download_failed` | network or Hugging Face error |
| `disk_full` | not enough free space for a download |
| `oom` | an allocation failure the worker caught. If macOS kills the process instead, the app sees the process exit |
| `internal` | anything else |

## Process lifecycle (app side)

States: `stopped`, `starting` (spawned, waiting for `ready`), `idle`, `loading`, `busy`, `crashed`. If the process exits unexpectedly, any in-flight work counts as failed. The app shows the exit status and the tail of stderr, and the user can restart the worker. The model must then be loaded again.
