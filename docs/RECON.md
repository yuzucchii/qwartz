# Recon (Milestone 0)

Findings from reading the installed mflux source, run on 2026-12-13. Every API named here was checked against the installed package (`worker/.venv/lib/python3.13/site-packages/mflux`) with `inspect.signature` or by reading the code. Repo sizes come from the Hugging Face API at the revisions mflux pins.

Anything marked **verify in M2** was read in code but not yet run with real weights.

## 1. Machine

| | |
|---|---|
| Model | MacBook Pro (Mac17,2), Apple M5 (4 performance and 6 efficiency cores) |
| RAM | **16 GB** (`hw.memsize` = 17179869184) |
| GPU working set | `mx.device_info()["max_recommended_working_set_size"]` = **12.7 GB** |
| macOS | 27.2.1 (26B131), so the macOS 15 deployment target stands |
| Xcode / Swift | Xcode 27.2 (27B52), Swift 6.4.2 |
| Tools | `uv` 0.13.8, `git`, Homebrew, and `xcodegen` 2.49.1 (installed by the user after recon) |
| Disk | 94 GB free of 926 GB (90% used) |
| State at recon time | on battery (28%), 5.7 GB of swap in use, GPU 94% busy from another process |

16 GB puts this Mac in the lowest tier. Model choice and memory policy are driven by that.

## 2. Installed stack

`worker/` is a uv project (`qwartz` package, `src/` layout) pinned to **Python 3.13.18** (uv-managed, which is python-build-standalone; this helps M6 packaging). mflux needs Python ≥ 3.11.

| Package | Version | Note |
|---|---|---|
| mflux | **0.24.0** (latest; the brief assumed 0.21.0) | pinned `==0.24.0` |
| mlx-lm | 0.32.2 (latest) | pinned `==0.32.2`, added 2026-12-13 for the chat worker (§17) |
| mlx | 0.32.5 | mflux pins `>=0.32,<0.33` |
| torch | 2.15.0 | hard dependency of mflux; 608 MB of the 1.2 GB venv |
| huggingface-hub | 1.33.0 | `hf_xet` and `hf_transfer` both installed |
| transformers | 5.24.1 | |

Importing the Qwen-2.1 edit stack takes about 1.4 s warm.

## 3. Scope: brief versus the user's direction

The brief is Qwen-Image-2.1 only ("other models" are out of scope). The user's message (2026-12-13) supersedes that: Qwartz should cover the mflux families **z-image, qwen image, anima, iris, "dream lite", ming image and flux**, and it should **show the Mac's resources** in the GUI. Reliability matters more than looks for now.

Consequences:
- The "small model registry" in the brief becomes the core abstraction: a family adapter maps protocol requests to the right mflux class.
- Qwen-Image-2.1 is still the first family to wire end to end (M2), because it has the richest feature set (text-to-image, edit, mask, RGBA).
- **"dream lite" does not exist in mflux 0.24.0.** No module, alias, README or source text matches `dream.?lite`. The user means **DreamLite** ([ByteVisionLab/DreamLite](https://github.com/ByteVisionLab/DreamLite), ECCV 2026). It's a 0.39B pruned mobile U-Net with a Qwen-VL text encoder, doing text-to-image and instruction editing in one network. Base runs 28 steps with CFG; Mobile runs 4 steps without CFG. Both are 1024². Weights are `carlofkl/DreamLite-base` and `carlofkl/DreamLite-mobile` (branch `main` for the repo's own code, `diffusers` for Diffusers). The weights license is **non-commercial, research only**.
  - It is **PyTorch**: the repo's own `dreamlite` package (`requirements.txt` pins `transformers==4.57.3`, which conflicts with mflux's `transformers>=5.5`) or `DreamLitePipeline` in diffusers `main` (not yet in a stable release). Its `deploy/` folder is an iPhone app using CoreML (U-Net, VAE) and MLX Swift (text encoder).
  - Running it in Qwartz would need a **second engine backend** (PyTorch on MPS through diffusers, probably in a separate venv because of the transformers conflict). That is an architecture change, so it needs the user's approval. **Deferred** (user, 2026-12-13): Z-Image and Qwen-Image-2.1 come first.

## 4. One API shape for every family

None of the classes has separate `load` / `generate` functions (the brief's lead about Z-Image's `load`/`generate` does not hold in 0.24.0). Every family works the same way:

```python
model = SomeModel(quantize=None | 3..8, model_path="org/repo" | "/local/path" | None, model_config=ModelConfig.x(), ...)  # load (once)
image = model.generate_image(seed=..., prompt=..., num_inference_steps=..., width=..., height=..., ...)                   # generate (many times)
image.save(path=..., export_json_metadata=True)
```

- Construction resolves and downloads the weights, but **the parameters stay lazy** (`Qwen21Initializer.load_components`: "each one is read (and quantized) when a forward pass first needs it"). Real memory use appears on the first `generate_image`. `loaded` must therefore not report final memory.
- `model_path` takes a Hugging Face `org/repo`, a local folder or `None` (meaning the registry repo). This is how pre-quantized community checkpoints load. Their bit depth comes from the saved metadata, so pass `quantize=None`.
- `model_config` selects geometry, scheduler and defaults (for example the Turbo schedule). Always pass the factory for the entry the checkpoint was made from.

### Families (Python entry points)

All classes live under `mflux.models.<family>`. Default steps come from `mflux.cli.defaults.defaults.MODEL_INFERENCE_STEPS`. "img2img" means `image_path` and `image_strength` on `generate_image`.

| Family | Class (module) | `ModelConfig` factory | Default steps | img2img | Edit / references | Mask | Output |
|---|---|---|---|---|---|---|---|
| Qwen-Image-2.1 | `QwenImage21` (`qwen21.variants.txt2img.qwen_image_21`) | `qwen_image_21()`, `qwen_image_21_turbo()` | 40 / Turbo 8 | yes | no | no | RGB |
| Qwen-Image-2.1 edit | `QwenImage21Edit` (`qwen21.variants.edit.qwen_image_21_edit`) | same factories | 40 / Turbo 8 | via `strength` on the first reference | 1–10 `image_paths` | `mask_image`, `auto_mask` | **RGBA always** |
| Qwen-Image 2512 | `QwenImage` (`qwen.variants.txt2img.qwen_image`) | `qwen_image()` | 20 | yes | `QwenImageEdit` (2509/2511) | no | RGB |
| Z-Image | `ZImage` (`z_image.variants.z_image`) | `z_image_turbo()`, `z_image()` | Turbo 9 / base 50 | yes | no | no | RGB |
| Anima | `Anima` (`anima.variants.txt2img.anima`) | `anima_turbo()`, `anima_aesthetic()`, `anima_base()` | 10 / 30 / 30 | no | no | no | RGB |
| Iris 3B | `Iris` (`iris.variants.txt2img.iris`) | `iris_3b()` (turbo), `iris_3b_base()` | 4 / 100 | no | no | no | RGB (pixel-space, no VAE) |
| Ming-Image 0.1 Design | `MingImage` (`ming_image.variants.ming_image`) | `ming_image_design()` | 12 | no | no | no | RGBA (`--flatten-alpha` in CLI) |
| FLUX.1 | `Flux1`, `Flux1Kontext`, `Flux1Fill` (`flux.variants.*`) | `schnell()`, `dev()`, `krea_dev()`, `dev_kontext()`, `dev_fill()` | schnell 4 / dev 25 | yes | Kontext (1 image) | Fill | RGB |
| FLUX.2 Klein | `Flux2Klein`, `Flux2KleinEdit` (`flux2.variants.*`) | `flux2_klein_4b()`, `flux2_klein_9b()`, … | 4 (base 50) | yes | `image_paths` | no | RGB |
| FLUX.3 Klein | `Flux3Klein`, `Flux3KleinEdit` (`flux3.variants.*`) | `flux3_image_klein()`, `flux3_image_klein_base()` | 16 (base 50) | no | 1–10 `image_paths` | no | RGB |

Exact constructor and `generate_image` signatures are reproducible with the snippet in Appendix A. Per-flag support across the CLIs is in `mflux-capabilities --format json` (schema 1), which is machine-readable and could drive the UI's per-family parameter panel.

Constructor parameters that differ by family: `compute_precision` (Qwen-2.1, Z-Image, Anima, FLUX.2, FLUX.3), `small_text_encoder` (Qwen-2.1, FLUX.2), `lora_paths`/`lora_scales`/`bake_lora` (everything except Iris and Ming), `low_ram` and `text_encoder_quantize` (Ming only), `float32` (Z-Image).

## 5. Qwen-Image-2.1 details

### Weights and IDs

| Registry key | Repo (pinned revision) | Aliases |
|---|---|---|
| `qwen-image-2.1` | `Qwen/Qwen-Image-2.1` @ `d26bb612…` | `qwen-2.1`, `qwen-image-21` |
| `qwen-image-2.1-turbo` | `Qwen/Qwen-Image-2.1-Turbo` @ `fc13ba19…` | `qwen-2.1-turbo`, `qwen-image-21-turbo`, `qwen-image-turbo-21` |

The brief's lead is confirmed: a `qwen-image-2.1-turbo` alias exists. Revisions come from `mflux.models.common.resolution.model_revisions.ModelRevisions.get(repo)` (the README cites `b3179ad`, but the code pins `d26bb61`).

Original checkpoints (pinned revisions):
- Base: 33.1 GB (text encoder 17.5, transformer 14.2, VAE 1.4).
- Turbo: 32.4 GB (text encoder 17.5, transformer 14.2, VAE 0.7).
- With `small_text_encoder=True`: the 17.5 GB `text_encoder` folder is skipped, but Qwen3.5-0.8B plus an adapter (about 2.1 GB) downloads instead.

Pre-quantized checkpoints (sizes from the HF API):

| Repo | Size | Text encoder | Vision tower + `lm_head` | Use |
|---|---|---|---|---|
| `mflux-community/qwen-image-2-1-turbo-mflux-q4` | **10.0 GB** | q4, 5.13 GB | **yes** (532 `visual.*`, 3 `lm_head`) | **default on 16 GB** |
| `mflux-community/qwen-image-2-1-mflux-q4` | 10.6 GB | q4, 5.13 GB | yes | base (40 steps) on 16 GB |
| `mflux-community/qwen-image-2-1-turbo-mflux-q8` | 17.8 GB | q8, 9.44 GB | yes (index pattern matches q4; not inspected) | 24–36 GB tier |
| `mlx-community/Qwen-Image-2.1-mflux-q4` (the brief's lead) | 9.6 GB | q4, 4.26 GB | **no** (text-only export) | **text-to-image only**; cannot edit, auto-mask, enhance or verify |
| `OsaurusAI/Qwen-Image-2.1-Turbo-mflux-4bit` | 10.6 GB | q4 | yes | alternative |

The brief's leads are corrected here:
- "Text encoder stays bf16 when you quantize" holds for `QwenImage21` (text-to-image) quantizing at load. `QwenImage21Edit` quantizes the text and vision encoder too, and the community q4/q8 repos above are edit exports with a quantized encoder.
- "Prefer `mlx-community/Qwen-Image-2.1-mflux-q4` on low-RAM machines": prefer `mflux-community/qwen-image-2-1-turbo-mflux-q4` instead, because the mlx-community repo cannot run the edit pipeline.
- "Dimensions probably multiples of 16": `QwenImage21LatentCreator.validate` (edit) requires **multiples of 32**. We use 32 for all of Qwen-2.1. Other families use `DIMENSION_STEP_PIXELS = 16`; check each in M2.
- bf16 peak of about 46 GB at 1024² is confirmed by the README (text encoder resident). The README gives about 27 GB peak at q8 for the ControlNet; there is no published q4 number.

### Which class for which screen

`QwenImage21Edit` does text-to-image (no references), editing with 1–10 references, masks, auto-mask, strength, KV cache, step cache, enhance-prompt, verify, LoRA, and RGBA. `QwenImage21` adds only classic img2img (`image_path`, `image_strength`) and `step_cache_ratio`; its output is RGB.

**Proposal:** run Qwen-2.1 through `QwenImage21Edit` for both Generate and Edit. On 16 GB only one model object fits, so using a single class avoids a reload when switching screens, and it gives transparency for free. Generate's "init image + strength" maps to `image_paths=[init]`, `strength=s`. That is not identical to `QwenImage21`'s img2img, because the reference also conditions the model (see Q4).

### Edit parameters (`QwenImage21Edit.generate_image`)

`seed, prompt, num_inference_steps=None, height=None, width=None, guidance=1.0, negative_prompt=None, image_paths=None, output_resolution=1024, use_kv_cache=True, mask_image=None, auto_mask=None, strength=1.0, use_step_cache=False, step_cache_threshold=0.12, enhance_prompt=False, verify=False, verify_retries=0, scheduler="linear"`

- Up to 10 references; the first one is the one edited (mask, auto-mask and strength act on it). If width and height are omitted, the **last** reference sets the aspect ratio and `output_resolution` sets the pixel budget.
- `auto_mask` is a text description ("the red shirt"), not a bool. The protocol field becomes a string or null.
- `use_step_cache` needs `use_kv_cache` and skips nothing under 10 steps, so it does nothing for Turbo (8 steps) or viggle (6 steps). The UI should disable it there.
- `enhance_prompt` and `verify` use the text encoder's own `lm_head` (1.2 GB bf16, 0.66 GB q8; about 0.3 GB at q4, an estimate). No extra download. The head is read lazily on first use. `model.rewrite_prompt(prompt, images)` shows the rewrite without generating.
- Turbo rejects `guidance != 1` and any scheduler other than `"linear"` (`Qwen21TurboScheduler.check_generate`).

### viggle_turbo

`ViggleTurboScheduler` is registered as `"viggle_turbo"` when `mflux.models.qwen21.model.qwen21_scheduler` is imported. It requires exactly **6 steps**, is valid only on the **base** model (Turbo rejects it), and needs Viggle's distilled LoRA passed as `lora_paths=[...]`. **mflux does not name or download that LoRA anywhere**: no repo ID in the source. Without it, the scheduler runs the base model on 6 nodes, which looks bad. See Q5.

### Small text encoder

`small_text_encoder=True` replaces the 8B Qwen3-VL encoder with Qwen3.5-0.8B plus a 158M adapter (`AiArtLab/zen-image-edit`). It is English only, numerals in rendered text can come out wrong, and auto-mask, enhance-prompt and verify raise errors with it. It could be the escape hatch if the q4 encoder doesn't fit at 16 GB. Prompt embeddings are cached per prompt in `model.prompt_cache`.

## 6. Progress, preview and cancel (all families)

Every family's model has `model.callbacks` (a `CallbackRegistry`). `register(obj)` subscribes `obj` by duck typing (`mflux/callbacks/callback.py`):

```python
call_before_loop(seed, prompt, latents, config, canny_image=None, depth_image=None, control_images=None)
call_in_loop(t, seed, prompt, latents, config, time_steps)      # may add a `denoised=` parameter to opt in
call_after_loop(seed, prompt, latents, config)
call_interrupt(t, seed, prompt, latents, config, time_steps)    # only on KeyboardInterrupt
```

I checked the loops of every family listed in §4 (FLUX.3 runs its loop in `flux3/variants/flux3_klein_core.py`). Each calls `ctx.before_loop` once and `ctx.in_loop(t, latents)` once per step, and catches only `KeyboardInterrupt`.

- **Progress:** `call_in_loop` gives `t` (0-based) and `config.num_inference_steps`. In `in_loop`, `latents` is still lazy (the loop runs `mx.eval(latents)` after the callbacks). Our callback should call `mx.eval(latents)` itself so step timing and ETA are real; the loop's own eval then does nothing.
- **Cancel between steps:** raise `mflux.utils.exceptions.StopImageGenerationException` from `call_in_loop` (or `call_before_loop`). It propagates out of `generate_image`, because nothing in the loops catches it (the edit model's `except Exception` only guards the optional prompt rewrite). Worst-case latency is one step. **Worker restart is not needed to cancel**, and the model stays loaded.
- **Preview:** `StepwiseHandler` shows how: `latent_creator.unpack_latents(...)` followed by `vae.decode(...)` (or `vae.decode_packed_latents` for FLUX.2; Iris has no VAE). A full VAE decode every step costs time and memory, so previews should be opt-in, every N steps, and probably off on 16 GB (see §8).
- `config.time_steps` is a tqdm bar; it writes to stderr, which the stdout guard covers.

## 7. Downloads and loading

- `PathResolution.resolve(path, patterns)` (in `mflux.models.common.resolution.path_resolution`) uses a local folder, then a **complete** HF-cached snapshot, then `snapshot_download(repo_id, allow_patterns=..., revision=ModelRevisions.get(repo))`. Patterns come from each family's weight definition (`Qwen21WeightDefinition.get_download_patterns()`, `ZImageWeightDefinition…` and so on). Saved mflux exports add `[0-9]*.safetensors` shard patterns.
- **As built (M2), `qwartz/downloads.py`:**
  - `snapshot_download(..., dry_run=True)` (huggingface_hub 1.33) returns `DryRunFileInfo(commit_hash, file_size, filename, local_path, is_cached, will_download)` per file. That gives the commit, the total and the missing bytes for the disk check (missing plus 2 GiB of headroom).
  - The model is then built with `model_path=<snapshot folder>`, which `PathResolution` treats as a local folder (`exists_locally`). That skips mflux's own `ModelRevisions` pin, which could name a different commit of a community repo and trigger a second download.
  - **Byte progress:** `snapshot_download` creates a bar named `huggingface_hub.snapshot_download` from `tqdm_class` (it must subclass `huggingface_hub.utils.tqdm`, which pops `name`). Every file's `_AggregatedTqdm.update` feeds that bar, for xet and plain HTTP alike. Counting that bar's `update(n)` gives bytes written to disk.
  - **Cancel: hf_xet has no per-download abort.** `xet_get` passes `progress.update_progress` to Rust as a callback, and the only abort is `abort_xet_session()` → `sigint_abort()`, which is global and meant for Ctrl-C. So the transfer runs in a **child process** (`python -m qwartz.downloads REPO COMMIT PATTERNS`) that prints `{"done": n}` lines, and cancel terminates its process group (SIGTERM, then SIGKILL after 3 s). Verified on the real repo: `cancelled` within one 0.2 s poll and no process left behind.
  - **No resume in huggingface_hub 1.33:** `_download_to_tmp_and_move` writes each attempt to a fresh `<blob>.<uuid8>.incomplete` (PR #4228) and deletes it in a `finally`. A killed child never runs that `finally`, so the worker deletes the `.incomplete` files the attempt created, and sweeps any untouched for an hour (crash leftovers) before the next download. Finished files are kept, so a retry only fetches the files still missing.
  - **Manifest:** after a complete download, the plan (`filename → size`) is saved to `~/Library/Caches/qwartz/manifests/<org>--<name>@<commit>.json`. With a manifest and every file at size, a later `load` skips the network entirely, so it works offline.
- `ModelRevisions` pins only the official repos. For community repos (`mflux-community/…`), our registry should pin a revision itself for reproducibility.
- The HF cache (`~/.cache/huggingface/hub`) has **no image weights yet**. The `Qwen--Qwen-Image-2.1` and `vanch007--…Heretic…` folders are empty 4 KB stubs.
- mflux's own cache is `~/Library/Caches/mflux` (`MFLUX_CACHE_DIR`; LoRAs in `…/loras`). The small text encoder adapter goes there.

## 8. Memory: quantization, low-RAM, reporting

### Quantization

`quantize=` (CLI `-q`) accepts 3, 4, 5, 6 or 8 (`QUANTIZE_CHOICES`) and quantizes at load: `WeightApplier.apply_and_quantize` with each weight definition's `quantization_predicate`. The original weights download in full first, so quantizing Qwen-2.1 at load means a 32–33 GB download. Pre-quantized repos avoid that and are what the 16 GB tier should use.

### What `--low-ram` does in the CLI

`CallbackManager._register_memory_saver` and `MemorySaver`:
- set `mx.set_cache_limit(1 GB)`, clear the cache and reset the peak, and turn on tiled VAE decode (`model.tiling_config = TilingConfig()` from `mflux.models.common.vae.tiling_config`);
- **delete the text encoder after encoding** (`model.text_encoder = None`, and so on);
- delete the transformer after the loop unless there are several seeds.

**Important for a long-lived worker:** even *without* `--low-ram`, the CLI registers a `MemorySaver` that drops the text encoders after every encode ("they are never needed post-encode"). A worker must **not** register `MemorySaver`. Otherwise the second prompt fails ("The text encoder was released by the memory saver; reload the model for a new prompt.").

**Worker low-RAM policy (proposal):** apply the cheap parts ourselves, which are the cache limit (`mx.set_cache_limit`), tiled VAE (`model.tiling_config = TilingConfig(vae_decode_tile_size=512)`) and `gc.collect()` plus `mx.clear_cache()` after each job. Leave every module resident. Whether a q4 Qwen-2.1 (about 10 GB of weights) plus activations at 1024² fits under the 12.7 GB working set is **the M2 measurement**. If it doesn't, the options are: drop the text encoder after encoding and rebuild the model on the next new prompt (the prompt cache makes repeat seeds free; weights load lazily from an mmap'd SSD file), use `small_text_encoder`, or cap the resolution.

### Memory reporting (MLX 0.32.5)

Top-level functions: `mx.get_active_memory()`, `mx.get_peak_memory()`, `mx.get_cache_memory()`, `mx.reset_peak_memory()`, `mx.set_cache_limit()`, `mx.set_memory_limit()`, `mx.set_wired_limit()`, `mx.clear_cache()`, and `mx.device_info()` (`memory_size`, `max_recommended_working_set_size`, `architecture`, `device_name`). The deprecated `mx.metal.get_active_memory` still exists; we won't use it. All return bytes.

### RGBA and metadata

- RGBA comes only from `QwenImage21Edit` (always 4 channels; the prompt decides whether the alpha is transparent) and from Ming. `QwenImage21` decodes RGB (the VAE's alpha channel carries masks, not content). The output must be PNG, WebP or TIFF to keep alpha.
- `GeneratedImage.save(path, export_json_metadata=True)` writes `<path minus extension>.metadata.json` next to the image, and also embeds the metadata in the file (EXIF and PNG text) unless `ImageUtil.embed_metadata_enabled` is false (the CLI's `--no-exif`). The metadata records seed, steps, guidance, quantization, LoRAs, step cache, scheduler, small encoder and so on, which is enough for "Reuse settings".

### Measured on this Mac (M2, 2026-12-13)

Conditions: on battery, with a VM, Firefox, Finder and Claude open (about 15 GB of the 16 GB used and 5.3 GB already swapped before the worker started). Memory was sampled once a second with `footprint`, `vm.swapusage` and `kern.memorystatus_vm_pressure_level`.

**Z-Image Turbo q4** (`mflux-community/z-image-turbo-mflux-q4`), low-RAM policy on, 768×768, 9 steps:

| | first image (cold) | second image (warm) |
|---|---|---|
| total | 30.1 s | 27.0 s |
| per step | 6.8 s for step 1, then ~2.6 s | ~2.7–2.8 s |
| `mx.get_peak_memory()` | 6.53 GB | 6.63 GB |

- Construction (`load`) is instant (lazy). MLX active memory is 0 after `load`, 2.31 GB between jobs, and about 6.4 GB during the denoising steps. The worker's footprint peaked at **7.8 GB**.
- The kernel pressure level briefly reached 2 (warning), and swap grew 5.3 → 9.7 GB as macOS paged out the other apps. It fits, but on a loaded 16 GB Mac it costs the other apps.
- Cancel landed one step after the request (at step 2). The model stayed loaded, and the next job could run without reloading.

**Qwen-Image-2.1 Turbo q4** (`mflux-community/qwen-image-2-1-turbo-mflux-q4`: text encoder 5.13 GB, transformer 4.15 GB, VAE 0.68 GB), via `QwenImage21Edit`, low-RAM policy on, 8 steps:

| | text-to-image 768² | edit, 1 reference, `output_resolution` 768 |
|---|---|---|
| total | 36.1 s | 64.7 s (32 s before step 1: the reference through the VL encoder and VAE) |
| per step | ~3.3 s | ~3.6 s |
| `mx.get_peak_memory()` | **14.16 GB** | **15.01 GB** |
| MLX active between jobs | 9.43 GB | 10.26 GB |

- Outputs are RGBA as expected (alpha 253–255 for an opaque photo prompt).
- The worker's footprint peaked at **13.3 GB**. The pressure level was at warning (2) for 37 of the 94 one-second samples and critical (4) for one, and swap peaked at 13.4 GB. Step times stayed steady, so the transformer itself isn't thrashing. It **works on 16 GB, but at the edge**, past the 12.7 GB recommended working set.
- The cause is that every component stays resident between jobs (about 10 GB). The 5.1 GB text encoder only runs once per prompt. **User's decision (2026-12-13): this is acceptable, not an issue.** Going past the working set and into swap is fine, and slower generations are an accepted cost. So unloading the text encoder between prompts is **not planned**, and Qwen-2.1 defaults to 1024 px like every other model. It stays an idea for an opt-in setting: drop the encoder after encoding and rebuild it lazily for the next prompt. That would cost a few seconds per prompt and cut the steady state to about 5 GB. mflux's `MemorySaver` deletes it for good (`model.text_encoder = None`), which is why the worker can't use it as is.
- At worker shutdown, Python's `resource_tracker` warns about one leaked semaphore. That's tqdm's multiprocessing lock, skipped by `os._exit`, and the tracker reclaims it. Harmless.

### Hugging Face cache layout (huggingface_hub 1.33)

`models--org--name/blobs/<hash>` entries are **symlinks into a shared content-addressed store**, `~/.cache/huggingface/blobs/<xx>/<sha256>`. So `du` on a repo folder shows kilobytes, not gigabytes. Follow the links (`ls -L`, or `Path.stat()`) to see the real sizes. The disk-space check uses the HF cache's volume, which holds both.

## 9. Resource monitoring (Swift side, no root needed)

Each of these was checked on this Mac:

| Metric | Source |
|---|---|
| GPU utilization | IOKit `IOAccelerator` → `PerformanceStatistics` → `Device Utilization %`, `Renderer Utilization %`, `In use system memory` |
| Memory used, wired, compressed | `host_statistics64(HOST_VM_INFO64)` (`vm_statistics64`; page size 16 KB) |
| Memory pressure | `kern.memorystatus_vm_pressure_level` sysctl (1 normal, 2 warn, 4 critical), or `DispatchSource.makeMemoryPressureSource` |
| Swap | `vm.swapusage` sysctl (`xsw_usage`) |
| CPU per core | `host_processor_info(PROCESSOR_CPU_LOAD_INFO)` tick deltas |
| Worker process memory | `proc_pid_rusage(pid, RUSAGE_INFO_V4)` → `ri_phys_footprint` (the worker is our child process) |
| MLX active, cache, peak | from the worker over the protocol (`mx.get_*_memory`) |
| Thermal | `ProcessInfo.thermalState` and its notification |
| Battery, power source | `IOPSCopyPowerSourcesInfo` (IOKit power sources) |
| Disk free | `URLResourceValues.volumeAvailableCapacityForImportantUsage` (output folder and HF cache volume) |

Not available without root: `powermetrics` (GPU or package power, ANE), so it's out of scope.

mflux's `BatterySaver` (stop below N% when on battery) is CLI-only. The app can apply its own battery policy from IOKit power sources instead.

## 10. Proposed RAM-tier defaults

Sizes are download sizes, roughly the resident weight size for pre-quantized repos. "Fits" is judged against the 12.7 GB GPU working set on a 16 GB machine and is **to be confirmed by measurement in M2**.

| Tier | Default model | Other models that should work |
|---|---|---|
| **≤ 16 GB** (this Mac) | **Z-Image Turbo q4** (`mflux-community/z-image-turbo-mflux-q4`, 5.9 GB), low-RAM policy on, max 1024 px, no previews (user's choice, §13) | Qwen-2.1 Turbo q4 (10.0 GB, tight), Anima q4 or q8 (3.1 / 4.0 GB), Iris 3B Turbo q4 or q8 (5.0 / 8.0 GB), FLUX.2 Klein 4B q4 (4.6 GB), FLUX.3 Klein q4 (5.3 GB), FLUX.1 schnell q4 (9.6 GB, tight). **Not viable:** Ming q4 (13.5 GB), Qwen-Image 2512 q4 (27.6 GB) |
| 24–36 GB | Qwen-2.1 Turbo or base **q8** (17.8 GB) | everything above at q8; Ming q4 or q8 |
| ≥ 48 GB | bf16 allowed (Qwen-2.1 peak about 46 GB) | originals with quantize-at-load |

**What the app does (M5, `RAMTier`):** under 23 GB is small (16 GB, and 18 GB Macs, which can't hold Qwen's 15 GB peak with low-RAM off), under 47 GB is medium, and anything larger is large. Small starts Generate on Z-Image Turbo q4 with the low-RAM policy on and no live previews. Medium and large start on Qwen-2.1 Turbo q4 with low-RAM off and previews on. Edit always starts on Qwen-2.1 Turbo q4, because only Qwen-2.1 edits. **The registry has no q8 or bf16 checkpoints yet**, so the 24–36 GB and ≥ 48 GB rows above stay proposals: medium and large give the same defaults until those checkpoints are added and measured. Saved choices in Settings always win over tier defaults. The model is unloaded after 10 minutes without a job (choices: never, 5, 10, 15, 30 or 60 minutes), checked every 30 s, and never while a job is queued or running.

On M1-family chips (`machdep.cpu.brand_string` contains "M1"), pass `compute_precision=mx.float16` to the classes that accept it. This Mac is an M5, so bf16 stays the default.

## 11. How the brief's leads held up

| Lead | Finding |
|---|---|
| `mflux-generate-qwen-2.1` with t2i, img2img and `-q 4/8` | Confirmed (`QwenImage21`). |
| Text encoder stays bf16 when quantizing | True for `QwenImage21` quantizing at load. Not true for `QwenImage21Edit` or the community q4/q8 exports. |
| `-edit` with 10 refs, RGBA, KV cache, mask, auto-mask, strength, enhance-prompt, verify, step cache | Confirmed (`QwenImage21Edit`). `auto_mask` is a text description, not a bool. |
| `--scheduler viggle_turbo`, 6 steps | Confirmed: base model only, exactly 6 steps, LoRA not supplied by mflux. |
| Z-Image `load`/`generate` for Python callers | Not in 0.24.0. All families use constructor plus `generate_image`. |
| 7.1B DiT plus 8B Qwen3-VL; base 40 steps, Turbo 8 | Confirmed. |
| Up to 2048×2048, multiples of 16 | 2048² works (README: q8 plus VAE tiling). Qwen-2.1 needs **multiples of 32**. |
| `--low-ram`, `--compute-precision float16` | Exist. Low-RAM is CLI wiring (§8); compute precision is a constructor argument. |
| Weights `mflux-community/qwen-image-2-1-mflux-bf16` | Not checked. The original `Qwen/Qwen-Image-2.1` is the bf16 source mflux uses. |
| `mlx-community/Qwen-Image-2.1-mflux-q4` for low RAM | Exists (9.6 GB) but is **text-only**. Use `mflux-community/qwen-image-2-1-turbo-mflux-q4`. |
| `qwen-image-2.1-turbo` alias | Confirmed. |
| bf16 peak about 46 GB | Confirmed by README. |
| Metadata JSON next to each image | Confirmed (`export_json_metadata=True` gives `*.metadata.json`). |

## 12. Protocol changes this implies

These are drafted in [PROTOCOL.md](PROTOCOL.md):
- `load` takes `family`, `model` (registry key), `checkpoint` (repo or path), `quantize` and `low_ram`, instead of the bare `variant`.
- `loaded` cannot report final memory, because weights are lazy. Memory goes in a separate `stats` event, which the worker also sends after each job.
- `edit.auto_mask` becomes a string or null. Add `use_kv_cache`, `use_step_cache`, `enhance_prompt` and `verify`.
- Cancel stays in the worker (exception between steps); no restart.

## 13. Decisions (user, 2026-12-13)

1. **DreamLite:** it's [ByteVisionLab/DreamLite](https://github.com/ByteVisionLab/DreamLite), not an mflux model (§3). Deferred.
2. **Priority:** get **Z-Image and Qwen-Image-2.1** working first, **quantized to fit 16 GB**. That means the pre-quantized q4 checkpoints in §10: `mflux-community/z-image-turbo-mflux-q4` (5.9 GB) and `mflux-community/qwen-image-2-1-turbo-mflux-q4` (10.0 GB), plus the Qwen base q4 (10.6 GB) when the user picks the 40-step model. Quantizing ourselves would first download the 32–33 GB originals.
3. **Default model on 16 GB: Z-Image Turbo q4.**
4. **Qwen-2.1 runs through `QwenImage21Edit` for every screen.** Generate's init image maps to an edit with `strength = 1 − image_strength` (the two parameters run in opposite directions; see below).
5. **viggle_turbo: hidden.** The user has no LoRA for it.
6. **Family order after the two priorities:** FLUX.2/FLUX.3 Klein, then Anima, then Iris, then FLUX.1. Ming waits for a 24 GB+ Mac.
7. **Git:** one commit per milestone on `main`, local only.
8. **XcodeGen:** installed by the user (2.49.1).

### Two "strength" parameters, opposite directions

- mflux img2img (`image_strength`, as in `ZImage.generate_image` and `QwenImage21.generate_image`): `Config.init_time_step = max(1, int(steps × strength))`, so **higher keeps more of the init image** ("0.0 means no influence"; CLI default 0.4).
- Qwen-2.1 edit (`strength`): "skips the first `1 − strength` of the schedule", so **1.0 starts from pure noise** and lower keeps more of the source.

The protocol keeps both names with their mflux meanings (`generate.image_strength`, `edit.strength`), and `PROTOCOL.md` documents the direction of each. The UI should label them accordingly ("Image influence" versus "Amount of change").

### More facts found while building

- `Config` silently rounds width and height **down** to multiples of 16 (`16 * (width // 16)`). The worker rejects non-multiples so the output is the size the app asked for.
- `ZImage.generate_image` defaults to `num_inference_steps=4`, but the registry default for Z-Image Turbo is 9. The worker always passes steps explicitly.
- `GeneratedImage.save(path, overwrite=False)` may change the file name when the path exists (`ImageUtil.resolve_output_path`). The worker saves with `overwrite=True`, because the app picks the paths.

## 14. Building the app (M3, 2026-12-13)

### Measured in the app

The Debug app with the real engine on this Mac (other apps open, 6.2 GB already swapped), Z-Image Turbo q4, low-RAM policy on, 768×768, 9 steps:

- First image in the GUI: **29.7 s** including the lazy load, `mx.get_peak_memory()` 6.5 GB. MLX active between jobs was 2.3 GB. The worker's footprint peaked at **7.7 GB**.
- Cancel at step 4 of 9: the job ended within a step and the model stayed loaded (MLX 2.3 GB, state Ready).
- SIGKILL during step 2 (Worker → Simulate Worker Crash): the banner said the worker was killed and showed the last log lines, and the app kept running. Restart Worker came back as "Ready (no model loaded)" in about 4 s with a 0.3 GB worker. The next image reloaded the model and took 29.6 s.
- Over the 122 one-second samples, the pressure level was at warning (2) 9 times and never critical. Swap went from 6.2 to 8.0 GB.

### macOS facts that shaped `WorkerClient`

- **`FileHandle.bytes` starves when two pipes are read at once.** With both stdout and stderr read through `FileHandle.AsyncBytes` (the brief's `bytes.lines`), events stopped arriving and the hosted tests hung for minutes. `WorkerClient` uses one `Thread` per pipe doing blocking `read(2)` into an `AsyncStream<Data>`, and that has been reliable. `AsyncLineSequence` would also split on U+2028, U+2029 and U+0085, which JSON allows unescaped inside strings (the worker writes `ensure_ascii=False`). So lines are split on the `\n` byte instead.
- **Privacy prompts block the worker (resolved 2026-12-13: the repo moved to `~/qwartz.nosync`, outside the protected folders, and no prompt has appeared since).** The repo was on `~/Desktop` (a protected folder), and the Debug build is ad hoc signed, so its privacy identity is its cdhash. After every code change, the first worker launch asks "Qwartz would like to access files in your Desktop folder". Python blocks on that request until it is answered. tccd logs `Failed to match existing code requirement … kTCCServiceSystemPolicyDesktopFolder` followed by `AUTHREQ_PROMPTING`. The worker then starts the second Allow is clicked (seen at 05:37:25 → 05:39:26). Rebuilding without changing the code keeps the cdhash and doesn't prompt. Ways out: keep the repo outside Desktop, Documents and Downloads (for example `~/Developer`), or sign Debug builds with a stable certificate (none is installed now). Release builds bundle the worker (M6), so they don't read the Desktop.
- Xcode gives the app `DYLD_*`, `__XPC_*` and `XCTest*` variables, both when run and when testing. They aren't the cause of the stall above, but the worker doesn't need them, so `WorkerClient.workerEnvironment` drops them along with `PYTHONPATH` and `PYTHONHOME`.
- The worker used to send a job's terminal event before marking itself free, so a job sent right after `done` could get `busy`. The worker now releases first (PROTOCOL.md, Concurrency).

## 15. Edit screen and custom models (M4, 2026-12-13)

### Custom models folder

- The folder is `$XDG_CONFIG_HOME/qwartz/models` when that variable is an absolute path, else `~/.config/qwartz/models`. A GUI app only sees `XDG_CONFIG_HOME` if it was set with `launchctl setenv`; setting it in a shell profile is not enough. So the app resolves the folder itself and passes `--models-dir` to the worker. `QWARTZ_MODELS_DIR` overrides it, and the tests use it so they never read the real folder. On this Mac `XDG_CONFIG_HOME` is unset, so the folder is `~/.config/qwartz/models`.
- Each folder or symlink in it is one model. Its base is found from `qwartz.toml` (`base`, `label`), then `mflux_model.json` (`base_model` or `model_name`), then the folder's name matched against mflux's aliases. Name matching tries the link's name, then the target folder's name. The rules live in `registry.scan_custom`, and PROTOCOL.md lists the messages shown for folders that can't be used.
- **The user's example**, `~/models/Qwen-Image-2.1-Heretic-mlx-4bit`, was made with mflux 0.20.0. It has no `mflux_model.json`, and the index metadata says `quantization_level: '4'`. It takes 9.6 GB on disk. mflux's `ModelChecker` passes it as `qwen-image-2.1`, so the name identifies it as the 40-step base model with guidance.

### Configs written by transformers 5.x

- The Heretic `text_encoder/config.json` was written by transformers 5.17, which folds `rope_scaling` and `rope_theta` into one `rope_parameters` dict. The Turbo checkpoint's config (transformers 5.3) has the old keys. mflux 0.24 reads only the old ones: `config["rope_scaling"]["mrope_section"]` and `config["rope_theta"]` (`common_models/qwen3_vl/qwen3_vl_language_model.py:33,47`). The load fails with `KeyError: 'rope_scaling'`, in mflux's own CLI as well. The vision config's keys are filtered by the vision model's signature, so its new rope keys don't matter. Nothing else differs between the two folders' configs, apart from diffusers version strings.
- **Fix:** `qwartz/compat.py`. For a local folder whose configs only have `rope_parameters`, the worker builds a mirror in `~/Library/Caches/qwartz/compat/<name>-<sha1 of path>/`. Every file in the mirror is a symlink to the original, except the translated configs, which gain `rope_scaling` and `rope_theta` and keep the new keys. mflux loads the mirror, and the model folder is never written. The mirror is rebuilt at each load, so it follows the folder, and hidden entries (`.cache`) are skipped.

### Measured: Heretic q4 through the worker (low-RAM policy, 512², 12 steps, seed 7)

| | text-to-image | edit, 1 reference + painted mask |
|---|---|---|
| total | 22.9 s (cold, including the lazy load) | 63.1 s |
| `mx.get_peak_memory()` | 14.15 GB | 15.01 GB |
| MLX active between jobs | 9.43 GB | 10.26 GB |

These peaks match the 768² Turbo run in §8 (14.16 and 15.01 GB). Peak memory is set by the components (text encoder plus transformer), not by the image size. The masked edit changed only the masked area: the lighthouse became the oak tree the prompt asked for, and the coast stayed as it was.

### Masks

- mflux converts `mask_image` to L and resizes it to the output's width and height. A mask painted on the first reference would therefore be stretched whenever the output's shape differed from it. With a painted mask, the app sends an explicit width and height: the first reference's shape at the chosen resolution, snapped to the model's multiple (`ImageSize.fitted(ratio:…)`). Without one, mflux's rule stands and the **last** reference sets the shape (§5).
- The app writes the mask as an 8-bit grey PNG, `<output stem>.mask.png`, next to the output (white means repaint). Strokes are stored in 0…1 image coordinates from the top left, so window size doesn't matter. Reuse Settings on an edit can't rebuild strokes from the PNG, so the mask starts empty.

### Image formats

The worker opens references and init images with Pillow (mflux's `open_oriented`). Pillow 13.0 in the worker venv reads PNG, JPEG, WebP, AVIF, TIFF, BMP and GIF, but **not HEIC/HEIF**, the iPhone's default; `pillow-heif` isn't installed. ImageIO reads HEIC, so the app's own checks passed and the job failed in the worker. The queue now converts any image Pillow can't open into an upright PNG in `~/Library/Caches/Qwartz/converted` just before sending (`WorkerImage`), capped at 4096 px on the long side (mflux resizes to the output size anyway), written atomically and pruned after 30 days. The job and History keep the original path, but the real engine's sidecar records the converted copy's path in `image_paths`.

## 16. Hand check on screen (M4–M5, 2026-12-13)

This used the Debug build, the fake engine and a scratch output folder, driven in the background through computer use. History was backed up first and restored afterwards.

- **Worked by mouse or button:**
  - selecting a History cell, which fills the detail pane;
  - Reuse Settings for a generate (the form gets the prompt, 768×768, the fixed seed and 9 steps) and for an edit (the reference, prompt and model come back, and the mask starts empty, as intended);
  - Use as Reference into Edit;
  - painting a mask with the brush and cutting it with the eraser (the `.mask.png` matched the strokes, gap included);
  - running the masked edit (`<stem>.mask.png` written next to the image, and the History row marked as an edit with a painted mask);
  - the simulated download dialogs;
  - the Live preview switch in Settings.
- **Relaunch:** after Quit and a new launch, Live preview was still on, and both new History rows were there and reusable.
- **Pop-up menus**, checked later with full-screen control:
  - **Right-click menu** on a History image: it lists Reuse Settings, Use as Reference, Use as Init Image, Copy Image, Reveal in Finder and Move to Trash…. Move to Trash… asks first, and Cancel keeps the image.
  - **More menu** in the detail pane: it lists the same actions. Move to Trash… then "Move to Trash" sent the test image and its sidecar to the Trash and removed the row.
  - **Settings pickers:** idle unload (Never to 60 minutes) and Generate model (built-in models plus the user's Heretic folder under Custom) both changed and saved their values (`idleUnloadMinutes`, `defaultGenerateModel`). Afterwards both were set back and the keys removed.
- **Models folder:** this used a scratch folder set through `QWARTZ_MODELS_DIR`, and the user's own folder wasn't touched.
  - Open Models Folder created the missing folder and opened it in Finder.
  - After stand-in folders were added, Refresh Models listed the FLUX and ControlNet folders as unusable with their reasons.
  - The same launch opened the user's History file with the fields added for image-to-image imports, a lightweight SwiftData migration. History opened without the "can't be saved" note, and the file was then restored.
  - The reference strip's right-click menu is driven in the test process (`HandCheckTests.theReferenceStripMenuReordersAndRemoves`).

## 17. Chat and installer recon (2026-12-13)

Facts behind Milestones 7 (installer) and 8 (chat), from the recon for `docs/superpowers/specs/2026-12-13-installer-chat-design.md`. Sources:
- `mlx_lm/` is the mlx-lm 0.32.2 source, installed in `worker/.venv/lib/python3.13/site-packages/mlx_lm/` and identical to the PyPI wheel (sha256 `5c099124…dc04`);
- `huggingface_hub/` is huggingface_hub 1.33.0 in the same venv;
- the Hub API, called anonymously with curl;
- the two chat repos' configs, templates, indexes and one safetensors header (a ranged request). No weights were downloaded or loaded, and no token was used.

Anything marked **unverified** was read in code but not yet run.

### mlx-lm 0.32.2, the chat backend

- **Dependency.** It needs Python ≥ 3.11, `mlx>=0.32.2` on Darwin, `transformers>=5.7.0`, numpy, sentencepiece, protobuf, pyyaml and jinja2, all already in the venv. It also imports `regex` (the tool parsers) and `tqdm` without declaring them; both come with mflux. `uv add 'mlx-lm==0.32.2'` resolved 87 packages (86 before), and the lock gained only mlx-lm: mlx 0.32.5, mflux 0.24.0, transformers 5.24.1 and torch 2.15.0 didn't move. The wheel is 546 KB. Pinned exactly, like mflux. Check it again when mflux allows mlx 0.33.
- **Load.** `load(path_or_hf_repo, tokenizer_config=None, model_config=None, adapter_path=None, lazy=False, return_config=False, revision=None, trust_remote_code=False)` returns `(model, TokenizerWrapper)` (`mlx_lm/utils.py:648`).
  - A path that doesn't exist goes to `snapshot_download` (`_download`, `utils.py:265-293`). So the worker passes only an existing folder, never a repo id.
  - `lazy=False` evaluates every parameter, so the weights are read at load (`utils.py:601-602`).
  - Weights come only from `model*.safetensors` (`utils.py:449`).
  - A `model_file` key in `config.json` needs `trust_remote_code=True` (`utils.py:458-470`). Without that key, no Python from the model folder runs, so the `.py` files some repos ship (Phi's `modeling_phi3.py`) are never executed.
  - The class comes from `config["model_type"]` through `MODEL_REMAPPING` (`utils.py:48`, `:220`); `architectures` matters for one entry only. `models/` holds over 100 model modules (and some helpers), including `qwen3_5.py` and `phi3.py`. The list of supported types can be read from the package files without importing mlx.
  - `load_model` converts these quantizations at load (`utils.py:518-580`): bitnet, mxfp4, mxfp8, fp8, compressed-tensors, modelopt, awq and gptq. bitsandbytes and unknown methods fall through. **Unverified:** whether those conversions produce good output.
  - The tokenizer loads through `AutoTokenizer.from_pretrained(path)` without `trust_remote_code` (`tokenizer_utils.py:719`). `load` uses it that way; only `sharded_load` passes `trust_remote_code: True` (`utils.py:799`), and Qwartz doesn't use it.
  - Stop tokens: `load_config` replaces `eos_token_id` with `generation_config.json`'s when there is one (`utils.py:363-377`), and `TokenizerWrapper` adds the tokenizer's own eos (`tokenizer_utils.py:359-361`).
- **Generation.** `stream_generate(model, tokenizer, prompt, max_tokens=256, draft_model=None, stream=generation_stream, **kwargs)` (`generate.py:667`).
  - The other kwargs go to `generate_step` (`generate.py:313-327`): `sampler`, `logits_processors`, `max_kv_size`, `prompt_cache` (updated in place), `prefill_step_size=2048`, `kv_bits` and `prompt_progress_callback(done, total)`.
  - A string prompt is encoded as is, so the caller applies the chat template first. `max_tokens=0` raises; -1 means no limit.
  - Each `GenerationResponse` has `text` (a segment), `token`, `logprobs`, `prompt_tokens`, `prompt_tps`, `generation_tokens`, `generation_tps`, `peak_memory` (GB, from the global `mx.get_peak_memory()`) and `finish_reason` (`"stop"`, `"length"` or None) (`generate.py:276-302`, `:746-771`). It stops only on eos ids; there is no stop-string argument.
  - **Stopping early is clean.** Breaking out of the loop and closing the generator runs `wired_limit`'s `finally`, which synchronizes the stream (`generate.py:238-272`). An exception raised in `prompt_progress_callback` aborts the prefill between 2048-token chunks (`generate.py:436-463`).
- **Sampling** (`sample_utils.py`).
  - `make_sampler(temp=0.0, top_p=0.0, min_p=0.0, min_tokens_to_keep=1, top_k=0, …)` (`:13`): temp 0 is greedy, `top_p` applies only for 0 < p < 1, `top_k` only above 0, and `min_p` only when non-zero.
  - `make_logits_processors(logit_bias, repetition_penalty, repetition_context_size=20, presence_penalty, presence_context_size=20, frequency_…)` (`:76`). The presence penalty looks only at the last 20 tokens by default.
  - Sampling draws from the global `mx.random.categorical` (`:272-273`).
- **Prompt caches** (`models/cache.py`).
  - `make_prompt_cache(model, max_kv_size)` defers to `model.make_cache()` when it exists, which ignores `max_kv_size` (`:15-32`). `kv_bits` skips `ArraysCache`.
  - `save_prompt_cache` and `load_prompt_cache` are at `:43` and `:82`; `can_trim_prompt_cache` and `trim_prompt_cache` at `:115-138`.
  - `ArraysCache` (`:596`) keeps the base class's `is_trimmable() → False` (`:164`). Qwen3.5 uses it for its 24 linear-attention layers (`models/qwen3_5.py:347-348`), so **a Qwen3.5 cache can't be trimmed**: a prompt that differs anywhere before its end means prefilling again. `RotatingKVCache` (sliding windows: gemma3_text, gpt_oss, cohere2, olmo3, …) is trimmable only while `offset < max_size` (`:544-545`), so a reply can make it untrimmable; the worker then drops the kept cache rather than build on one holding the reply.
  - The server keeps snapshots in `LRUPromptCache` (`cache.py:1599`) and splits each prompt into system, user and a short thinking tail, so it can cache at the end of the user part (`server.py:619-747`).
- **Templates, thinking and tools** (`tokenizer_utils.py`).
  - `apply_chat_template` passes extra kwargs (`tools`, `enable_thinking`) to the template and sets `enable_thinking` to `has_thinking` when the caller leaves it out (`:391-404`). So thinking is on by default for any model that has it, and the worker passes it explicitly.
  - `has_thinking` is true when the vocabulary has `<think>` and `</think>` (`:265-304`, `:450`).
  - `has_tool_calling`, `tool_call_start`, `tool_call_end` and `tool_parser` are at `:486-519`. The parser is inferred from the template (`:629-672`): `<tool_call>\n<function=` selects `qwen3_coder`, whose markers are `<tool_call>` and `</tool_call>` (`tool_parsers/qwen3_coder.py:122-124`). `[TOOL_CALLS]` in a template selects `mistral` (`:657-658`), whose end marker is `""` (`tool_parsers/mistral.py:11-12`); mlx-lm's state machine then has no way out of the tool state, so the call runs to the end of the reply (`generate.py:1072-1074`).
- **Process-wide side effects.** These are why chat runs in a second worker process:
  - At import it lowers `RLIMIT_NOFILE` to (2048, 4096) for good (`utils.py:39`). Children inherit that.
  - It sets `TRANSFORMERS_NO_ADVISORY_WARNINGS` (`__init__.py:7`) and creates `generation_stream` with `mx.new_thread_local_stream` (`generate.py:234`).
  - It imports transformers (`tokenizer_utils.py`, `generate.py`), which loads torch: 1.28 s and 231 MB RSS in a fresh process. The image worker already loads both through mflux, so there it costs almost nothing, while a separate chat process pays about 0.23 GB before any weights.
  - For the length of each `stream_generate`, `wired_limit` raises the wired limit to `max_recommended_working_set_size` (12.7 GB here) and restores it afterwards (`generate.py:238-272`, `utils.py:74-83`). In one process that limit would cover an image model's memory too. **Unverified:** how wired pages interact with swap.
  - It calls `mx.clear_cache()` every 256 tokens (`generate.py:479`) and after each prefill chunk.
  - Its warnings use `print()`, which the worker's stdout guard sends to the log.

### The two default chat models

| | DeepSeek-V4 Qwen3.5 9B (quality default) | Phi-3.5 mini (fast default) |
|---|---|---|
| Repo | `digiflow/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-MLX-4bit` | `tbhrc/phi_3_5_mini_instruct_4bit` |
| Pinned sha | `6471ad9cbc5f4de34601d52380bfc0fabdfffc7f` | `ba906a71b6d19447f5fc3c9bfcf115ba2e0f6fe6` |
| License, gating | Apache-2.0, not gated | MIT, not gated |
| Download | 5,975,599,072 B in 16 files; the first shard alone is 5,349,769,710 B | 2,152,174,857 B in 13 files (2,152,083,759 B without its three `.py` files) |
| Format | MLX 4-bit affine, group 64: `"quantization"` in `config.json`, safetensors header `{"format":"mlx"}`. Converted by NovaMLX | MLX 4-bit, group 64. A byte-for-byte copy of `mlx-community/Phi-3.5-mini-instruct-4bit` (every blobId matches), converted with mlx-lm 0.17.0 |
| mlx-lm module | `qwen3_5` (reads `text_config`; `models/qwen3_5.py:399-405`) | `phi3` (longrope), no `sanitize` |
| Weights in memory | **5.04 GB**: `Model.sanitize` drops the 0.91 GB bf16 vision tower (333 tensors; `qwen3_5.py:429-443`). The card says about 4.8 GB wired | **2.15 GB** |
| KV cache | **32 KiB per token** (8 full-attention layers × 4 KV heads × 256 × 2 × 2 B; 1 GiB at 32k) plus about 49 MiB of fixed linear-attention state (24 layers, fp32) | **384 KiB per token** (32 layers × 32 KV heads × 96 × 2 × 2 B; 1.5 GiB at 4k, 3 GiB at 8k) |
| Cache can be trimmed | no (`ArraysCache`) | yes (`KVCache`) |
| Thinking | yes, on by default | none |
| Tools | `qwen3_coder` XML | none (`has_tool_calling` false) |
| Stop tokens | {248044, 248046} | {32000, 32007}; Microsoft also lists 32001 `<|assistant|>` |
| Sampling defaults in the repo | none | none (no `generation_config.json`) |

- Statically, both load with stock `mlx_lm.load`. Emulating `load_model(strict=True)` from the headers and configs gave 927 of 927 parameters for Qwen (after `sanitize`) and 455 of 455 for Phi, with nothing missing, extra or misshapen. Qwen's `conv1d` is already in MLX layout (BF16 [8192, 4, 1]), so `TextModel.sanitize` adds no +1 to its norms (`qwen3_5.py:350-372`). **Unverified at runtime:** whether the converter baked that +1 in (if not, the output is garbage); tokenizer loading under transformers 5.24.1; speed on the M5 (bandwidth puts Qwen near 30 tok/s at most, Phi near 70).
- **Qwen's template** (`chat_template.jinja` at the pinned sha):
  - it renders `tools` as JSON at the very top of the system turn (`:55-67`);
  - it merges only the first one or two system or developer messages and silently skips any later ones (`:42-54`, `:85`);
  - the generation prompt is `<|im_start|>assistant\n<think>\n` with thinking on, and `…<think>\n\n</think>\n\n` with it off (`:164-171`). With thinking on, the output starts inside the reasoning with no opening tag;
  - it renders `reasoning_content` only for assistant turns after the last user message, which is the agent's tool loop (`:73-83`, `:100-101`);
  - it renders past tool calls in the trained `<function=…><parameter=…>` form only when `arguments` is an object (`:110-127`); a string falls back to a JSON form (`:128-144`);
  - tool results become `<tool_response>` blocks inside a user turn (`:149-160`).
- **Qwen's sampling**, from upstream Qwen3.5-9B: with thinking, temp 1.0, top_p 0.95, top_k 20, min_p 0, presence 1.5; without, temp 0.7, top_p 0.8, top_k 20, presence 1.5. Qwen says `/think` and `/nothink` aren't supported.
- **Phi's template** has only system (when non-empty), user and assistant. A `tool` message is silently dropped, and `'<|assistant|>\n' + message['content']` fails on a null `content`. Microsoft's example decodes greedily (temp 0). `SuScaledRoPE` in mlx-lm always uses `long_factor` (`models/rope_utils.py:50`), where Hugging Face uses `short_factor` below 4096 tokens, so short-context numerics differ slightly. **Unverified:** the effect on quality.
- Qwen is an "uncensored" finetune with no refusals (its card).

**Memory budget on this Mac.** The working set is 12.7 GB. With the user's apps open and nothing generating, swap already sat at 5.9 of 7.2 GB, with about 0.33 GB of pages free.

| Pair | Estimate | Verdict |
|---|---|---|
| Qwen chat (8k context) + Z-Image peak | 5.3 + 6.6 ≈ 11.9 GB | fits, barely |
| Qwen chat + Qwen-Image (10 GB resident, 15 GB peak) | about 20 GB | doesn't fit |
| Phi (4k context) + Z-Image peak | 3.6 + 6.6 ≈ 10.3 GB | fits |
| Phi + Qwen-Image | about 18.7 GB | doesn't fit |

The 12.7 GB working set is a per-process Metal figure, so a second process gains no physical memory, and pages one process wires can't be swapped out from under the other.

### Hugging Face: the `hf` CLI, local folders and the API (huggingface_hub 1.33)

- **`huggingface-cli` is a stub** that says to use `hf` and exits 1 (`huggingface_hub/cli/deprecated_cli.py:9-35`). There are two `hf` installs: the venv's 1.33.0 and the user's pipx 2.6.0 in `~/.local/bin`, whose `download --help` is identical. A GUI app has no PATH, and the venv's console script has an absolute shebang, so the helper runs `python -m huggingface_hub.cli.hf` (verified to work).
- **`hf download REPO [FILES…]`** flags (`cli/download.py:40-93`): `--repo-type`, `--revision`, `--include` and `--exclude` (repeatable globs, one value each), `--cache-dir`, `--local-dir` (not with `--cache-dir`), `--force-download`, `--dry-run`, `--token` and `--max-workers` (default 8). The global `--format auto|human|agent|json|quiet` applies.
- **Output.** `--format json` prints `{"path": "<local dir>"}` on stdout. With `auto`, the mode is agent mode when `is_agent()` matches the environment against a harness registry fetched from the Hub and cached for 24 h in `HF_HOME/.agent_harnesses.json` (`utils/_detect_agent.py:72-105`). The registry seen at recon had 40 harnesses; it reads the standard `AI_AGENT` and `AGENT`, and each harness's own variables (Claude Code: `CLAUDECODE` or `CLAUDE_CODE`). Non-human modes turn the progress bars off unless `HF_HUB_DISABLE_PROGRESS_BARS` is set, which wins (`cli/_output.py:65-76`). So with `--format json` and `HF_HUB_DISABLE_PROGRESS_BARS=0` the detection no longer changes what `hf` prints; the helper still removes `AI_AGENT`, `AGENT`, `CLAUDECODE` and `CLAUDE_CODE` from its environment as a precaution. The registry fetch itself happens at every start, even with `--format json`.
- **Progress** goes to stderr through tqdm. The byte bars ("Downloading", "Reconstructing … X / Y") use `disable=None`, so tqdm hides them when stderr isn't a TTY; `TQDM_POSITION=-1` forces them on (`utils/tqdm.py:220-230`, `:324-343`). Verified: with `HF_HUB_DISABLE_PROGRESS_BARS=0 TQDM_POSITION=-1 --format json`, stdout carries only the JSON, and stderr carries `\r`- and `ESC[A`-laden lines such as `Reconstructing (incomplete total...): … 3.87kB / 20.0MB`, whose total grows as files start. That reconstruction bar counts bytes written to disk and moves only when xet flushes; the transfer bar (`Downloading bytes: …`), which counts bytes from the network, is the one that moves smoothly, and the hub helper's progress follows it (Measured, below). The tqdm text can change between versions (1.33 here, 2.6 on the user's PATH).
- **Errors.** Every known error exits 1 with `Error: …` on stderr (`cli/hf.py:172-184`, `cli/_errors.py:128-150`). A missing repo gives "Repository not found."; the gated `meta-llama/Llama-3.2-1B` gives "Access denied. This repository requires approval." An unknown exception prints a traceback and also exits 1.
- **`--local-dir` layout.** The files are real files, not links. Next to them it writes `.cache/huggingface/download/<path>.metadata` (three lines: commit, etag, time), `.lock` files, `trees/<commit>.json` (the full listing with sizes and sha256), a `.gitignore` holding `*`, and `CACHEDIR.TAG` (`_local_folder.py:249`, `:445-471`). **The metadata doesn't record the repo id**, so Qwartz writes its own record.
- **Resume is per file.** Each attempt writes `<short hash>.<etag>.<uuid8>.incomplete` and unlinks it only when Python unwinds (`file_download.py:2003`, `:2045`, `_local_folder.py:93-95`). A killed `hf` leaves those files behind, and nothing in huggingface_hub sweeps them later, because the next attempt's uuid differs; so the hub helper deletes them itself while it holds the folder's install lock (PROTOCOL, install). An unfinished file starts over. A re-run with everything present takes 0.42 s and transfers nothing.
- **Locks.** Each file's download runs inside `WeakFileLock(<path>.lock)` next to its `.metadata` (`file_download.py:1503`, `_local_folder.py:249-250`), a `filelock` 4.5.3 `flock` lock, so a held `.lock` marks a download in progress. Verified on this Mac: an exclusive `flock` taken by a process stays held through a child given the descriptor with `pass_fds` after the parent is SIGKILLed, and is free once both exit. `killpg` on a pid that isn't a group leader fails with `ESRCH`; `killpg` on a dead leader's pid still reaches the rest of its group. 597 of the 600 processes launchd had started led their own process group.
- **Pinning to a full sha writes nothing into the Hugging Face cache.** `_cache_commit_hash_for_specific_revision` returns early when the revision is the commit (`file_download.py:725-743`). Unpinned, even `--local-dir` and `--dry-run` write `refs/main` stubs (`_snapshot_download.py:424-432`), and `hf cache ls` then reports inconsistencies. Verified both ways.
- Other details:
  - a file already in the Hugging Face cache is copied with `shutil.copyfile` (`file_download.py:1487`), which on macOS most likely duplicates the bytes rather than cloning them;
  - `--dry-run` prints sizes as strings such as `"2.1G"` and still creates `.cache/huggingface/download/*.lock`;
  - `hf` has no search command, but `hf models ls` and `hf cache verify --local-dir` exist.
- **Search API** (`HfApi.list_models`, `hf_api.py:2410-2434`; sorts `created_at`, `downloads`, `last_modified`, `likes`, `trending_score`, always descending):
  - `filter=mlx` lets GGUF repos tagged `mlx` through. `library=mlx` is silently ignored, and `apps=mlx-lm` still returns GGUF repos.
  - `library_name` is unreliable: `lmstudio-community/Qwen3.5-9B-MLX-4bit` and `mlx-community/Qwen3.5-0.8B-4bit` say `transformers`.
  - `pipeline_tag=text-generation` hides most MLX Qwen3.5 repos, which are tagged `image-text-to-text`.
  - `expand[]=usedStorage` returns HTTP 400 in list calls; `safetensors`, `config` and `xetEnabled` work. `usedStorage` would mislead anyway, since it counts history and every variant.
  - `filter=mflux` and `author=mflux-community` return the mflux repos (library `mflux`, tags `mflux` and `mlx`, API config `{}`).
  - **The Hub's safetensors `parameters` count unpacked parameters for MLX-quantized repos:** digiflow reports `{"U32": 8952741888, "BF16": 457071856}` (total 9,409,813,744) and Phi `{"U32": 3820879872, "F16": 199680}`. So dtype sizes don't give bytes. Counted per dtype, `U32 × (bits / 8 + 4 / group size) + (BF16 + F16) × 2` does (4 bits, group 64): 5,950,061,024 for digiflow against 5,950,219,560 bytes of `.safetensors` in its tree, and 2,149,644,288 for Phi against 2,149,696,133 (both −0.003%, rechecked 2026-12-13). Charging every parameter at the quantized rate gives 5.29 GB for digiflow (−11%), because its bf16 tensors (the vision tower among them) cost 2 bytes each. Search results use the per-dtype estimate; `inspect` uses the tree.
  - **The API's `config` is trimmed** to `architectures`, `model_type`, `tokenizer_config` and sometimes `quantization_config`: digiflow's is `{"bits": 4}` with no group size, and Phi's has no quantization at all (also in `list_models` with `expand[]=config`). So a search result takes the bits from the repo name (`4bit`) when the config lacks them, and the group size defaults to 64, mlx-lm's default.
  - The tree API (`/api/models/<repo>/tree/<rev>?recursive=true`) gives exact per-file bytes in 0.12–0.34 s and paginates with a Link header. `?blobs=true` gives the same sizes plus every other field in 0.29–0.39 s.
  - Signals for classifying a repo: mflux repos have `transformer/`, `text_encoder/` and `vae/` folders of `N.safetensors` with index metadata `{"quantization_level":"4","mflux_version":"0.18.0"}`; bitsandbytes has `quant_method: "bitsandbytes"` (U8); AWQ and GPTQ have `awq` or `gptq` (I32); FP8 has `compressed-tensors` (F8_E4M3); GGUF repos have config `{}` and a `gguf` field.
  - Anonymous calls work and only log an "unauthenticated requests" warning.

### Token

- huggingface_hub's order is OIDC, then `HF_TOKEN`, then `HUGGING_FACE_HUB_TOKEN` (`utils/_auth.py:146-147`), then the token file at `$HF_HOME/token` (`:152`). It never reads `HUGGING_FACE_API`, the key in the user's `.env`.
- The user is logged in with `hf auth login`: `~/.cache/huggingface/token` (mode 600) and `stored_tokens` exist. It is a browser OAuth token, refreshed automatically by 1.33, that expires on 2027-01-09. Only its shape was checked, never its value. An `HF_TOKEN` in a child's environment would override that login.
- `--token` shows in `ps`, and the CLI itself warns about it. An environment variable is the right channel; same-user processes can read it, as they can the token file.
- Builds are ad hoc signed, so a Keychain item would prompt after every rebuild, and a hosted test reading it would block (the same kind of problem as §14). The Settings token therefore lives in a 0600 file until M6 signs the app.

### Folders already on this Mac

- **The user's Heretic folder was made with `hf download --local-dir`** (`~/models/Qwen-Image-2.1-Heretic-mlx-4bit`, linked into the models folder). It still holds **eight empty `.incomplete` files from 11 Dec** in `.cache/huggingface/download/text_encoder/`.
  - The original download's text-encoder shards 3–7 never finished (no `.metadata`).
  - `text_encoder/3.safetensors` (8 KB) and the index were rewritten at 20:28 that day, so the index now names shards 0–3, and all four are present.
  - The model generates and edits (§15).
  - So the spec's first completeness rule, "any `*.incomplete` file means incomplete", would turn this working model Unusable. PROTOCOL.md therefore ignores an `.incomplete` file that is **empty and more than an hour old** (the same age as the leftover sweep in `downloads.py`), **while no `.lock` in its folder is held**; the shard checks still catch a file that never arrived. A fresh or non-empty `.incomplete` still makes a folder incomplete, which keeps the planned test (`test_incomplete_markers_make_a_folder_incomplete`).
  - Age alone isn't enough: all eight markers and the eight shards' `.lock` files date from 19:51:01–04, while shards 0–2 finished at 19:58–20:02 (their `.metadata` times). A live xet download can keep its marker empty, at its start time, for the whole transfer, so an hour-long download would look dead after an hour. The held lock tells them apart.
- The Hugging Face cache holds refs-only stubs for digiflow (10 Dec, 08:24, the minute the pipx `hf` was linked, so an earlier unpinned attempt), a lemuralabs Qwen3.6-27B and vanch007. The cache's blobs live in a shared store (`~/.cache/huggingface/hub/blobs/<xx>/<hash>`, 17 GB), so deleting a `models--…` folder wouldn't free them.
- Disk: 202 GiB free at recon time.

### Code that had to change (builder check, 2026-12-13)

- **Image worker.**
  - The command tables are module-global (`protocol.py:19-23`).
  - `ready.families`, the work dispatch, `stats` and `JobContext.step`'s image `progress` are image-shaped.
  - `ModelSpec` had no memory figures.
- **`scan_custom`.**
  - It called every folder it couldn't place Unusable, so both chat models would have shown as "Can't tell which model this is based on".
  - It accepted one `.safetensors` per component, so a half-finished `hf download` showed as usable.
  - `_identify` reads `qwartz.toml` and `mflux_model.json` before names, so it needs a folder.
- **Swift.**
  - `WorkerClient` hard-coded `-m qwartz --engine mflux|fake`, and `ReadyInfo.families` was required.
  - A line that couldn't be decoded was dropped even when it answered a pending request. That request never ended, and a work command left `activeWork` set, so every later work command got `busy`. `request` had no timeout.
  - `workerEnvironment` passed the whole app environment on, an inherited `HF_TOKEN` included.
- **The app's single-worker assumptions.**
  - `AppModel` held one client, state, stats, log and idle clock, and `unload()` silently did nothing while the queue had work.
  - `JobQueue` had one `onFinished`, which took over Generate's result strip. It dropped the whole queue on any `WorkerError.exited` and couldn't report or cancel per owner.
  - Quit stopped only the image worker, and `ensureLoaded` downloaded silently (Generate asks first).

### Measured

**Installs through the hub helper (Task 9; huggingface_hub 1.33, hf_xet 1.8.2):**
- **Both defaults installed** through the helper: DeepSeek, 5,975,599,072 B, and Phi, 2,152,083,759 B. A pause then Resume, and a SIGKILL of the helper mid-install then Resume, both completed. No `.incomplete` file was left behind, and `scan` lists both as usable, with `builtin` set. The transfer rate averaged 40–90 MB/s, with bursts to 300 MB/s.
- **Where progress comes from.** `hf download` writes two tqdm bars to stderr (`TQDM_POSITION=-1`, not a TTY). Their lines are separated by `\r` or `\n`, and each is followed by `ESC[A`:
  1. **The transfer bar**, about every 0.1 s (the longest gap seen was 1.7 s). Its format is `XET_TRANSFER_BAR_FORMAT`, `"{desc}: {bar}| {n_fmt:>5}B{postfix:>12}"` (`utils/_xet_progress_reporting.py:14`), for example `Downloading bytes:           | 16.3kB            `, `Downloading bytes: █████     |  305MB, 18.5MB/s  ` and `Downloading bytes: ██████████|  586MB, 15.2MB/s  `.
     - `n_fmt` is unit-scaled with SI prefixes (k, M, G, T; tqdm's `format_sizeof`, three significant digits), so the count moves in 10 MB steps from 1 GB and in 100 MB steps from 10 GB. There is no "/ total".
     - The count is the bytes received from the network for the whole `hf` run, across files. HTTP downloads add to it too (`file_download.py:462`).
     - It can end a little below the files' sizes, because xet compresses: 586 MB for a 600 MB file.
  2. **The reconstruction (disk) bar**, only when buffered chunks are flushed: `Reconstructing (incomplete total...):  45%|████▍     |  268MB /  600MB, 7.84MB/s  `. It printed 5 lines in 37 s.
- **The fix.** The `.incomplete` file also grows in large flushes. The helper's first version read only the reconstruction bar (its pattern needs "X B / Y B") and the bytes on disk. So `done` stood still for 20–160 s at a time while 50–280 MB/s arrived, failing the plan's bar (no stall over 10 s while bytes arrive). `done` now follows the transfer bar plus what was already in place, never falling below the disk or the reconstruction bar, and `bytes_per_s` is the transfer bar's rate (PROTOCOL, install, Progress).
- **The compression gap.** The transfer count falls behind the files' bytes by a share of every byte fetched, a gap that grows for the whole install. Any flush (not only a finished file) brought the disk up to the true count and held `done` until the count made up the whole gap. A fake-clock run of `_Progress` with two 5 GB files and 500 MB flushes stalled up to 14 s at 15 MB/s with the measured ratio (586/600), and up to 30 s with a ratio of 0.9. The helper now adds an offset, the most the disk has been ahead of the transfer count (plus what was in place). It only rises, and never passes the bytes really received (up to the count's rounding). In the same run the longest stall is 0.7 s. The offset ratchets on the disk alone: an HTTP retry answered with 200 truncates the file and takes the bytes back from both bars (`file_download.py:404-416`), but the helper keeps the reconstruction bar's highest count, which would count the retried bytes twice.
- **Limit.** The transfer count's three significant digits mean 100 MB steps past 10 GB transferred (1 GB steps past 100 GB). Between flushes `done` moves only in those steps, more than 10 s apart below 10 MB/s, and `bytes_per_s` over its 5 s window moves in 20 MB/s steps. Both defaults transfer under 10 GB.
- **Checked after the fix:** a real install of `config.json` plus the 600 MB `model-00002-of-00002.safetensors` into a scratch folder sent 142 progress events over 48 s at about 17 MB/s. The longest wait between changes in `done` was 1.66 s, and the last event had `done == total`.
- **A partial file never resumes.** huggingface_hub 1.33 writes a fresh `<name>.<uuid8>.incomplete` on every attempt (`file_download.py:2003`). So a pause keeps the finished files, and the file in progress starts over. The Models screen says so at Pause and on the Paused row.

**The chat worker on the real models (Task 17, 2026-12-13; a scratch driver speaking PROTOCOL to `--role chat --engine mlxlm`, image worker stopped, Xcode tests running alongside):**

| | load | 1k-token prompt | generation | peak (MLX) | footprint loaded | 0.3 s after `unloaded` |
|---|---|---|---|---|---|---|
| Phi-3.5 mini 4-bit | 1.9 s | 1085 tokens at 1020 tok/s, first token 1.07 s | 45.7 tok/s | 3.11 GB | 2.38 GB | 291 MB |
| DeepSeek-V4 Qwen3.5 9B 4-bit | 3.0 s | 981 tokens at 449 tok/s (879 tok/s at 3.8k), first token 2.2 s | 24.7 tok/s | 6.08 GB | 5.27 GB | 332 MB |

- **Agent eval: 10 of 10 valid `generate_image` calls** (DeepSeek, think on, `tools: [ImageTool.schema]`, the default system prompt, one fresh request each, no cache). Every turn ended `tool_calls`, with no `tool_call_error` and no call markup left in the reasoning. Explicit details came through as arguments: "768 wide and 1024 tall" gave `width 768, height 1024`, "make 2 images" `count 2`, "seed 42" `seed 42`; the model wrote no answer text before calling. Each turn took 12–29 s (284–693 generated tokens, 290–2200 characters of reasoning, 23–25 tok/s), peak 5.76 GB. The lenient parser in plan Task 17 wasn't needed.
- **Memory after `unload` falls over about 0.3 s** after the event: 3.3 GB at 0.16 s, 1.06 GB at 0.2 s, 301 MB at 0.31 s (`footprint`, with a 3.8k-token prompt cache saved). MLX's own counters are 0 at the event; the process footprint follows as Metal returns the buffers. An image job's first step comes seconds after its `load` starts, so the image model never meets the chat model's memory.
- **The prompt-cache file stays.** On a 3,838-token chat, re-prefilling from nothing took 4.4 s to the first token, the cache restored from its file 0.96 s (file saved during `unload` in 0.28 s in all), and the snapshot kept in memory 0.25 s. The plan's bar for dropping the file was under about 2 s for 4k tokens.
- **Greedy equality.** With temperature 0, the reply after `unload`, reload and a restore from the file equals the reply from the snapshot kept in memory, character for character. A reply prefilled from nothing (`cache_key: null`) starts the same and diverges later (at character 518 of 626, and at 245 of 696 with the presence penalty off): the prompt is prefilled in different chunks, and 4-bit weights with bf16 activations round differently. Both replies are coherent. This isn't a cache bug, and it is why the check compares restored against kept.

**In the app (Task 17, 2026-12-13, the Debug build of `1cb1932`, driven through accessibility; both workers' `footprint` sampled every 0.25 s; about 5.6 GB of swap already in use by other apps at the start):**
- **The memory rule holds.** DeepSeek (think on, image tool on, the default system prompt, "Images from chat use" Z-Image Turbo low-RAM). `chat-worker.log` has `chat model unloaded` at 22:46:25.852 and `worker.log` has `constructing ZImage` at 22:46:25.856. In the samples the chat worker went from 5.6 GB to 319 MB, and only then did the image worker pass 1 GB (chat 287 MB at that moment). The image job peaked at about 7.5 GB, kept 2.8 GB loaded afterwards, and DeepSeek reloaded in 1.7 s in the same process with its prompt cache restored (478 tokens). The continuation described the image. Both process ids stayed the same from start to end; nothing was killed.
- **The turn after a tool loop reuses the cache.** The next user message after that loop logged no "doesn't match this prompt" line, so it prefilled only the new tokens (review fix chat-engine-1, snapshot at the end of the last user message). The cache saved at quit (917 tokens) was restored after a relaunch.
- **Qwen-Image-2.1 Turbo with DeepSeek.** DeepSeek saved its cache and unloaded at 22:49:52.353, and Qwen was constructed at .357. Qwen made a 768×1024 image in 51 s, 8 steps, low-RAM; the image worker peaked at 13.3 GB footprint, and swap rose from 10.6 GB to 15.6 GB. When the reply had to continue, the app unloaded Qwen (status line: "Unloaded Qwen-Image-2.1 Turbo to make room for DeepSeek-V4 Qwen3.5 9B.") at 22:50:44, DeepSeek loaded in 1.7 s and restored its cache (955 tokens), and swap fell back to 9.8 GB. No process was killed. It works at the edge of 16 GB; Z-Image Turbo stays the better default for the chat.
- **Cross-worker SIGKILLs.** A SIGKILL of the image worker while DeepSeek was answering: the banner said "The image worker was killed (SIGKILL)…" with Restart Image Worker, and the reply streamed on to the end (31 s of thinking, then eight lines). A SIGKILL of the chat worker at step 3 of a Z-Image job from Generate: the chat banner appeared, and the image finished (53 s, peak 6.1 GB). After Restart Chat Worker, the next message loaded DeepSeek and restored the cache saved before the kill (1379 tokens).
- **Quit** stopped the app and both workers with no process left, and saved the chat's cache (105 MB file for about 1.4k tokens).
- **Tokens in logs:** `grep -rEc "hf_[A-Za-z0-9]{6,}" ~/Library/Logs/Qwartz` finds 0 in `worker.log` and 0 in `chat-worker.log`.
- **Unasked image calls.** On the first turn ("what makes a lighthouse photo at dusk feel moody?"), DeepSeek answered and then called `generate_image` unasked. The user saw it too and asked for a stricter prompt that doesn't make the context longer.

**The default system prompt, measured (2026-12-14):** DeepSeek, think on, the app's default sampling (temperature 1.0) and reply cap, `tools: [ImageTool.schema]`, one fresh request per message, no prompt cache, a scratch driver speaking PROTOCOL to `--role chat --engine mlxlm`. The messages are 14 questions about images, photography, painting, prompts and settings, or unrelated ones, that must get a text answer (the lighthouse question is added); 10 image requests in varied phrasings; and 2 borderline ones, not scored. A separate agent wrote them, so they weren't tuned to the prompt. The earlier eval's 10 requests were also run with the winner. Each question was asked 2 or 3 times per prompt (the poster and palette questions up to 8), because one sample at temperature 1.0 says little.

| system prompt | unasked calls | the lighthouse question | requests missed | prompt tokens |
|---|---|---|---|---|
| the M8 default ("You can make images with the generate_image tool… Answer other questions directly.") | 6 of 56 (11%) | 2 of 9 | 2 of 10 | base |
| **"Use generate_image only when the user asks you to make an image, … answer everything else in text."** (now the default) | **2 of 56 (4%)** | **0 of 9** | **0 of 20** | +7 |
| "When the user asks for an image, call generate_image … Otherwise answer in text without calling it, even when the question is about images, photography or prompts." | 1 of 17 | 0 of 3 | 0 of 10 | +16 |
| the new default plus "never on your own to illustrate an answer" | 5 of 38 (13%) | 1 of 6 | 0 of 10 | +16 |
| the new default plus "only when the user asks for one" in the tool's description | 2 of 38 (5%) | 0 of 6 | 0 of 10 | +15 |

- **What fails.** Unasked calls come from questions that describe a picture: "Poster idea: a giant whale floating over a city skyline at noon. Is that too cliché?" (the old default called on 4 of 8, the new one on 1 of 8), and "Give me five hex colors for a calm autumn palette" (the new default 1 of 3, the tool-description variant 2 of 4). The model answers first and then reasons its way to a call ("It's implied they might want to generate one… acceptable to generate now as a demonstration"; "Let me also generate an image to complement this"). Naming illustration in the prompt made it worse.
- **The old default also lost requests,** and in the worse way: twice it answered "I've generated three distinct minimalist logo concepts…" with no call, so nothing was made. No other prompt did that.
- **Cost.** The new default adds 7 tokens to every request (480 for the shortest message, with the tool schema); the median time to the first token was 0.62 s against 0.70 s for the old one, which is noise. Every call made was valid; no `tool_call_error`.
- **Saved chats** keep their prompt, so `ChatModel.init` moves a chat whose prompt is an earlier default (`earlierDefaultSystemPrompts`) to the current one; a prompt the user edited stays as written.

*Checked by hand by the user (2026-12-13):* Return sends; Shift-Return adds a line; Return while composing Japanese text confirms the conversion and does not send.

## Appendix A: reproducing the API facts

Run these from the repo root with the worker venv:

```sh
worker/.venv/bin/mflux-capabilities --format json > /tmp/caps.json         # flags each CLI honours
worker/.venv/bin/python -c 'import inspect; from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit as C; print(inspect.signature(C.generate_image))'
worker/.venv/bin/python -c 'from mflux.models.common.config.model_config import AVAILABLE_MODELS as A; [print(k, v.model_name, v.aliases) for k, v in A.items()]'
worker/.venv/bin/python -c 'import mlx.core as mx; print(mx.device_info())'
```
