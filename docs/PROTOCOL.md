# Worker protocol (v1)

> **Status: DRAFT from Milestone 0.** It has the brief's shape, renamed and extended where [RECON.md](RECON.md) showed the brief's guesses were wrong. Milestone 1 finalizes it with the fake engine and pytest. From then on, this file is the single source of truth: change it first, then the worker and `WorkerClient`.

## Transport

- The app launches `worker/.venv/bin/python -m qwartz [--engine mflux|fake]` directly, with no shell and no `uv`.
- **stdin:** requests. **stdout:** events. Both are JSON Lines: one UTF-8 JSON object per line, `\n`-terminated, flushed after every message.
- **stderr:** human-readable logs only (Python logging, tqdm bars, tracebacks). The app writes it to a rolling log file and never parses it.
- At startup the worker duplicates fd 1 for the protocol and points fd 1 at stderr, so stray `print`, tqdm or C-level output can't corrupt the stream.

## Envelope

Every message has `"v": 1`.

- A request has `"id"` (a string chosen by the app, unique per worker session) and `"cmd"`.
- An event has `"event"`. Events caused by a request echo its `"id"`. Unsolicited events (`stats` on a timer, `ready` at startup) have `"id": null`.
- Unknown fields are ignored on both sides. An unknown `cmd` gets `error` with code `unknown_command`. The app must tolerate unknown `event` values.
- Paths are absolute POSIX paths. The app chooses every output path.

## Concurrency model

- One model in memory, one job (`generate` or `edit`) at a time. The **app** owns the queue; a job sent while one is running gets `error` with code `busy`.
- `cancel`, `stats` and `hello` are answered even while a job runs, because a reader thread handles them.
- A job ends with exactly one terminal event: `done`, `cancelled` or `error`.

## Commands and events

### hello, then ready

```json
→ {"v":1,"id":"1","cmd":"hello"}
← {"v":1,"id":"1","event":"ready","protocol":1,"engine":"mflux","mflux":"0.24.0","mlx":"0.32.5","python":"3.13.18",
   "chip":"Apple M5","ram_gb":16,"gpu_working_set_gb":12.7,"families":["qwen21","z_image","anima","iris","flux","flux2","flux3","ming"]}
```

### models: list the registry

```json
→ {"v":1,"id":"2","cmd":"models"}
← {"v":1,"id":"2","event":"models","models":[
    {"key":"qwen-image-2.1-turbo","family":"qwen21","label":"Qwen-Image-2.1 Turbo",
     "checkpoints":[{"repo":"mflux-community/qwen-image-2-1-turbo-mflux-q4","revision":"…","bits":4,"bytes":10000000000,"cached":false}],
     "default_steps":8,"guidance":false,"modes":["txt2img","edit"],"rgba":true,"size_multiple":32,"max_references":10}
  ]}
```

### download: fetch without loading

```json
→ {"v":1,"id":"3","cmd":"download","model":"qwen-image-2.1-turbo","checkpoint":"mflux-community/qwen-image-2-1-turbo-mflux-q4"}
← {"v":1,"id":"3","event":"download_progress","bytes":123,"total":10000000000}
← {"v":1,"id":"3","event":"downloaded","path":"/Users/…/snapshots/…","bytes":10000000000}
```

The worker checks free disk space against the dry-run total first; if it's short, it sends `error` with code `disk_full`.

### load, then loaded

```json
→ {"v":1,"id":"4","cmd":"load","model":"qwen-image-2.1-turbo","checkpoint":"mflux-community/qwen-image-2-1-turbo-mflux-q4",
   "quantize":null,"low_ram":true,"compute_precision":null,"small_text_encoder":false,"loras":[]}
← {"v":1,"id":"4","event":"download_progress","bytes":…,"total":…}      (only if not cached)
← {"v":1,"id":"4","event":"loaded","model":"qwen-image-2.1-turbo","bits":4,"lazy":true}
```

- `checkpoint` is a Hugging Face repo, a local path or null (null means the registry's default repo for `model`).
- `quantize` is null for pre-quantized checkpoints, or 3–8 to quantize at load.
- `loras` is `[{"path":"…","scale":1.0}]`, applied at construction. It's here so LoRAs can be added later; the UI doesn't expose it yet.
- **Weights are lazy:** `loaded` comes back quickly, and the real memory cost appears during the first job. Memory is reported by `stats`, not by `loaded`.
- Loading while another model is loaded unloads the old one first.

### generate (text-to-image, img2img)

```json
→ {"v":1,"id":"5","cmd":"generate","prompt":"…","negative_prompt":null,"seed":42,"steps":8,"guidance":null,
   "width":1024,"height":1024,"init_image":null,"strength":null,"scheduler":null,
   "output_path":"/…/5.png","preview_every":0}
← {"v":1,"id":"5","event":"progress","step":3,"of":8,"elapsed":12.4,"preview_path":null}
← {"v":1,"id":"5","event":"done","path":"/…/5.png","metadata_path":"/…/5.metadata.json","seconds":41.2,"seed":42,"peak_memory_gb":9.8}
```

- `null` means the family default (steps, guidance, scheduler).
- The worker validates against the loaded family (size multiple, img2img support, Turbo's `guidance` rules) and answers `bad_request` with a specific message.
- `preview_every: N` decodes a preview every N steps (0 means off). Each preview costs a VAE decode.

### edit (reference editing; Qwen-2.1, FLUX.2 Klein edit, FLUX.3 Klein edit)

```json
→ {"v":1,"id":"6","cmd":"edit","prompt":"…","seed":7,"steps":null,"references":["/a.png","/b.png"],
   "mask_path":null,"auto_mask":null,"strength":1.0,"output_resolution":1024,"width":null,"height":null,
   "use_kv_cache":true,"use_step_cache":false,"enhance_prompt":false,"verify":false,"verify_retries":0,
   "output_path":"/…/6.png","preview_every":0}
```

- `references`: 1–10 paths (the family's maximum applies). The first is the one edited. With no width or height given, the **last** one sets the aspect ratio.
- `auto_mask` is a **text description** of the region ("the red shirt") or null. It's ignored when `mask_path` is set.
- Fields a family doesn't support give `bad_request`; they are never silently ignored.
- Events are the same as for `generate`.

### cancel

```json
→ {"v":1,"id":"7","cmd":"cancel","target":"5"}
← {"v":1,"id":"5","event":"cancelled","at_step":3}
```

The worker stops at the next step boundary and the model **stays loaded**. Cancelling a job that already finished is a no-op (no event).

### stats

```json
→ {"v":1,"id":"8","cmd":"stats"}
← {"v":1,"id":"8","event":"stats","mlx_active_gb":9.1,"mlx_cache_gb":0.4,"mlx_peak_gb":10.2,"rss_gb":10.9,"model":"qwen-image-2.1-turbo"}
```

The worker also sends `stats` with `"id": null` after every job and after `load` or `unload`. System-wide metrics (CPU, GPU, pressure, swap, thermal, battery) are gathered by the app, not the worker.

### unload, shutdown

```json
→ {"v":1,"id":"9","cmd":"unload"}
← {"v":1,"id":"9","event":"unloaded"}
→ {"v":1,"id":"10","cmd":"shutdown"}
← {"v":1,"id":"10","event":"bye"}
```

### error

```json
← {"v":1,"id":"5","event":"error","code":"bad_request","message":"Qwen-Image-2.1 dimensions must be positive multiples of 32."}
```

| code | meaning |
|---|---|
| `bad_request` | invalid or unsupported parameters for the loaded model |
| `unknown_command` | unrecognised `cmd` |
| `busy` | a job is already running |
| `not_loaded` | job sent with no model loaded |
| `model_missing` | checkpoint not found locally or on Hugging Face |
| `download_failed` | network or Hugging Face error |
| `disk_full` | not enough free space for the download |
| `oom` | MLX or Metal allocation failure caught in Python (a hard OOM kill shows up as the process exiting instead) |
| `internal` | anything else; the traceback goes to stderr |

## Process lifecycle (app side)

States: `stopped`, `starting`, `idle`, `loading`, `busy`, `crashed`. If the process exits unexpectedly, the in-flight job fails, the app shows the exit status and the tail of stderr, and the user can restart the worker. The model must then be loaded again.
