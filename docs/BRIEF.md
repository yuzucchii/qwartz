# Build a native macOS app for local image generation with mflux + Qwen-Image-2.1

You're working on my Apple Silicon MacBook in an empty folder. Build a native Mac app (working name **<AppName>**; `<pkg>` = its snake_case form) that generates and edits images locally with **mflux** running **Qwen-Image-2.1**. I'll design the final UI myself later, so focus on a solid engine, clean architecture and functional, standard-macOS UI rather than visual polish.

First, save this brief verbatim as `docs/BRIEF.md` and create a `CLAUDE.md` that points to it, `docs/PROTOCOL.md` and `docs/RECON.md`, so future sessions can pick up where you left off.

## Architecture (decided, don't change without asking)

- **UI:** SwiftUI, Swift 6 language mode with strict concurrency, `@Observable` view models, SwiftData for history. Target macOS 15+ (lower it to 14 only if my Mac is on 14).
- **Engine:** a long-lived **Python worker process** running mflux ≥ 0.21.0, launched and owned by the app. It keeps the model loaded in memory between generations.
- **IPC:** newline-delimited JSON (JSON Lines) over the worker's stdin/stdout. stderr is for logs only.
- **One model in memory, one job at a time.** The Swift side owns the job queue. Switching variant or quantization means unloading (or restarting the worker) and then loading again.
- **Crash isolation:** if the worker dies (out of memory, segfault), the app survives, shows the error and can restart the worker.
- **Project generation:** XcodeGen (`project.yml` is committed; never hand-edit `.xcodeproj`). Build and test with `xcodebuild`.
- **Python tooling:** a `uv` project in `worker/` with pinned versions and the Python version mflux's `requires-python` allows.
- **Distribution:** Developer ID later, not the App Store. No App Sandbox for now.

Rejected alternatives, so don't propose them: embedding Python in the app process (PythonKit), porting the model to MLX Swift, or calling the mflux CLI once per image (it reloads the model every time). The CLI route is acceptable only as a documented fallback if the Python API turns out to be unusable.

## What I know about mflux + Qwen-Image-2.1 (leads only; verify each against the installed source before relying on it)

- mflux 0.20.0 added `mflux-generate-qwen-2.1` (text-to-image and img2img, `-q 4`/`-q 8`). Per the PR, the text encoder stays bf16 when you quantize.
- mflux 0.21.0 added `mflux-generate-qwen-2.1-edit`: instruction editing with up to 10 reference images, RGBA output, prefix KV caching, plus `--mask-image`, `--auto-mask`, `--strength`, `--enhance-prompt`, `--verify`, `--use-step-cache`. It also added `--scheduler viggle_turbo` (with Viggle's distilled turbo LoRA, 6 steps instead of 40) for both commands. In 0.21.0 the Z-Image commands expose `load`/`generate` for Python callers; check whether the Qwen-2.1 ones do too.
- The model is a 7.1B DiT plus an 8B Qwen3-VL text encoder. Base = 40 steps without guidance; Turbo (distilled) = 8 steps. Native output goes up to 2048×2048, and dimensions probably need to be multiples of 16.
- Flags seen in examples: `--model`, `--base-model qwen-image-2.1`, `--low-ram`, `--compute-precision float16` (M1-family GPUs), `--seed`, `--steps`, `--width/--height`.
- Weights I've seen: `mflux-community/qwen-image-2-1-mflux-bf16`, `mlx-community/Qwen-Image-2.1-mflux-q4` (~9.6 GB, pre-quantized, reportedly runs on 8 GB+ Macs, so prefer it on low-RAM machines), and the official `Qwen/Qwen-Image-2.1`. A turbo alias `qwen-image-2.1-turbo` may exist.
- Reported memory: bf16 peaks around 46 GB at 1024×1024.
- mflux can write a metadata JSON next to each image.

## Milestone 0: Recon (no app code yet)

1. Check the machine: chip, RAM (`sysctl hw.memsize`), macOS (`sw_vers`), Xcode version, and whether `uv` and `xcodegen` are installed. Ask me before installing anything system-wide.
2. Create `worker/` with uv, install the latest mflux, and read its source and the Qwen-2.1 README(s). Find:
   - the Python entry points for Qwen-2.1 text-to-image and edit (load once, generate many times),
   - any per-step callback or hook (for progress, previews and cancelling between steps),
   - the exact model IDs and aliases for Base and Turbo, the viggle_turbo LoRA, and which pre-quantized repos work,
   - how quantization, `--low-ram`, RGBA output and metadata saving are done in code,
   - how this MLX version reports memory use (function names have changed between versions).
3. Write `docs/RECON.md` with your findings, the exact functions you'll call, open questions and proposed RAM-tier defaults. **Then stop and give me a summary before writing the app.**

## Worker (Python)

Layout: `worker/src/<pkg>/` with `__main__.py`, `protocol.py`, `engine.py` (interface), `engine_fake.py`, `engine_mflux.py` and `downloads.py`; tests go in `worker/tests/`.

- **Protect stdout.** At startup, duplicate fd 1 for the protocol and redirect fd 1 to stderr (`os.dup`/`os.dup2`), so print, tqdm or C-level output from libraries can never corrupt the JSON stream. Flush after every message.
- **Threads:** a stdin reader thread puts commands on a queue and sets a cancel flag; generation runs on the main thread.
- **Cancel:** stop between steps if mflux exposes a step hook. Otherwise the app kills and restarts the worker, and the UI explains that cancelling means the model has to reload.
- **Fake engine** (`--engine fake`): same protocol, but it produces gradient/noise PNGs with simulated steps and delays. Use it for tests and for UI work without loading 15–40 GB.
- **Downloads:** fetch weights explicitly with `huggingface_hub`, report byte progress as events, check free disk space first, and use the standard HF cache.
- **Errors:** every failure becomes an `error` event with a code and a human-readable message; tracebacks go to stderr.
- **Tests (pytest):** protocol encoding/decoding, command handling and cancel, all with the fake engine. Never load the real model in tests.

### Protocol (write it in `docs/PROTOCOL.md` and treat that file as the single source of truth)

Every message has `"v": 1`. Requests carry an `id`, and events echo it. The app decides output paths.

```
→ {"v":1,"id":"1","cmd":"hello"}
← {"v":1,"id":"1","event":"ready","mflux":"0.21.x","mlx":"…","ram_gb":32,"chip":"Apple M…"}
→ {"v":1,"id":"2","cmd":"load","variant":"turbo","quantize":4,"low_ram":true}
← {"v":1,"id":"2","event":"download_progress","bytes":123,"total":456}
← {"v":1,"id":"2","event":"loaded","active_memory_gb":11.2}
→ {"v":1,"id":"3","cmd":"generate","prompt":"…","seed":42,"steps":8,"width":1024,"height":1024,"rgba":false,"init_image":null,"strength":null,"output_path":"/…/3.png"}
← {"v":1,"id":"3","event":"progress","step":3,"of":8,"preview_path":"/…/3_step3.png"}
← {"v":1,"id":"3","event":"done","path":"/…/3.png","metadata_path":"/…/3.json","seconds":41.2}
→ {"v":1,"id":"4","cmd":"edit","prompt":"…","references":["/a.png","/b.png"],"mask_path":null,"auto_mask":false,"strength":0.8,"output_path":"/…/4.png"}
→ {"v":1,"id":"5","cmd":"cancel","target":"3"}
→ {"v":1,"id":"6","cmd":"unload"}
→ {"v":1,"id":"7","cmd":"shutdown"}
← {"v":1,"id":"…","event":"error","code":"oom|bad_request|model_missing|…","message":"…"}
```

Rename fields to match whatever Recon finds.

## App (Swift)

- **`WorkerClient` (actor):** launches the worker, writes commands, reads stdout with `FileHandle.bytes.lines` into a `Codable` event enum that tolerates unknown events, and streams events through `AsyncStream`. It also writes stderr to a rolling log file, detects when the worker exits, and exposes the worker's state (stopped / starting / idle / loading / busy / crashed).
- **Launch the venv's Python directly** (`worker/.venv/bin/python -m <pkg>`), never through a shell or `uv`, because GUI apps don't inherit the shell's PATH. In Debug builds the worker directory comes from a scheme environment variable, with a Settings override.
- **RAM-tier defaults** from `ProcessInfo.physicalMemory` (refine them with Recon's findings): ≤16 GB → Turbo, pre-quantized 4-bit, `--low-ram`, max 1024 px; 24–36 GB → 8-bit (or 4-bit); ≥48 GB → bf16 allowed. On M1-family chips, use float16 compute.
- **Idle unload:** free the model after N idle minutes (a setting, default 10). This is a laptop.

UI (standard macOS idioms, functional, easy for me to restyle; keep views thin and put logic in view models):
- `NavigationSplitView` sidebar with **Generate**, **Edit** and **History**; parameters go in an `.inspector` panel.
- **Generate:** multi-line prompt; variant (Base 40 steps / Turbo 8 / Base + viggle_turbo 6); steps; seed (random or locked, plus a batch of N seeds); aspect-ratio presets and a validated custom size; quantization; low-RAM toggle; transparent (RGBA) output if supported; optional init image with strength (img2img). ⌘↩ starts a generation.
- **Edit:** drop up to 10 reference images (the first is the one being edited; the order can be changed); instruction prompt; mask painting on a `Canvas` (brush, eraser, size), exported as a PNG mask; auto-mask; strength; step cache; enhance-prompt only if Recon shows the memory cost is acceptable.
- **Progress:** step x/y, elapsed time and ETA, live preview if available, and a Cancel button.
- **Image view:** checkerboard behind transparent images; drag out, Copy, Reveal in Finder, "Use as reference" and "Reuse settings".
- **History:** a grid built from SwiftData plus the files in the output folder (default `~/Pictures/<AppName>`), each image with its full settings. Deleting moves files to the Trash.
- **Status:** model state, variant and memory in the toolbar; an Unload button; a Worker Log window.
- **Settings:** output folder, worker path, defaults and idle-unload minutes.

## Milestones (commit after each one, run the tests/builds and show me the results)

0. Recon, then stop for review.
1. Worker protocol, fake engine and pytest.
2. Real engine: download, load, text-to-image, progress, cancel and memory reporting, plus a small `scripts/worker-repl.py` to drive the worker by hand. Prove it works with one Turbo image at 768 px.
3. App skeleton: XcodeGen project, `WorkerClient`, and the Generate screen, first against the fake engine and then the real one. Include the crash → restart flow.
4. Edit mode with references and mask.
5. History, Settings, idle unload and RAM tiers.
6. *(Only when I ask)* Packaging: python-build-standalone inside the app bundle, dependencies installed at build time, every `.so`/`.dylib` signed, hardened runtime, notarization, and a model-download screen on first run. Design for this from the start (no hardcoded dev paths in release builds), but don't build it yet.

Not in scope for now: App Store, Intel Macs, cloud inference, training, other models, and LoRA management. Do keep a small model registry and leave room for LoRA parameters so these can be added later.

## Ground rules

- Don't invent mflux APIs or flags. If something in my notes isn't in the source, say so and adapt.
- Never load real weights in automated tests. Before the first real run, tell me the download size and the expected disk and RAM use.
- Ask before installing system-wide tools, downloading more than ~20 GB, or changing the architecture above.
- Keep `docs/PROTOCOL.md` and `docs/RECON.md` up to date. End each milestone with a short note on what works, what's next and any known issues.
