#!/usr/bin/env python3
"""Drive the Qwartz worker by hand. Standard library only; see docs/PROTOCOL.md for the commands.

Interactive:   scripts/worker-repl.py [--engine fake]
Scripted:      scripts/worker-repl.py -c "load z-image-turbo --low-ram; gen 'a lighthouse at dusk' --size 768; stats"

Shortcuts (anything starting with "{" is sent as raw JSON; "v" and "id" are filled in):
  hello | models | stats | unload | shutdown
  download MODEL [--checkpoint REPO_OR_PATH]
  load MODEL [--checkpoint C] [--low-ram] [--quantize N] [--precision float16|bfloat16]
  gen PROMPT [--seed N] [--steps N] [--size W[xH]] [--init PATH] [--image-strength S]
             [--guidance G] [--negative TEXT] [--out PATH] [--preview N]
  edit PROMPT --ref PATH [--ref PATH ...] [--mask PATH] [--auto-mask TEXT] [--strength S]
             [--resolution N] [--size WxH] [--seed N] [--steps N] [--out PATH] [--preview N]
  cancel [ID]          cancel ID, or the last work command
  sleep SECONDS        (scripted mode) pause before the next command
  wait                 (scripted mode) wait until every sent command has finished

In scripted mode each command waits for its final event before the next one is sent.
End a command with "&" to send it without waiting (for example: gen 'a cat' &; sleep 3; cancel).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TERMINAL = {"ready", "models", "stats", "downloaded", "loaded", "unloaded", "done", "cancelled", "error", "bye"}
WORK = {"download", "load", "unload", "generate", "edit"}


class Worker:
    def __init__(self, python: str, engine: str, log_path: str | None, verbose: bool):
        command = [python, "-m", "qwartz", "--engine", engine]
        self.log = open(log_path, "ab") if log_path else None
        self.proc = subprocess.Popen(
            command, cwd=ROOT / "worker", stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log
        )
        self.verbose = verbose
        self.ids = itertools.count(1)
        self.pending: dict[str, threading.Event] = {}
        self.last_work: str | None = None
        self.lock = threading.Lock()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def send(self, message: dict) -> str:
        request_id = str(message.setdefault("id", f"r{next(self.ids)}"))
        message.setdefault("v", 1)
        message = {k: v for k, v in message.items() if v is not None}
        done = threading.Event()
        with self.lock:
            # cancel gets no reply of its own: its target's final event carries the target's id.
            if message.get("cmd") != "cancel":
                self.pending[request_id] = done
            if message.get("cmd") in WORK:
                self.last_work = request_id
        line = json.dumps(message)
        print(f"→ {line}", flush=True)
        self.proc.stdin.write(line.encode() + b"\n")
        self.proc.stdin.flush()
        return request_id

    def wait(self, request_id: str) -> None:
        event = self.pending.get(request_id)
        while event is not None and not event.wait(0.2):
            if self.proc.poll() is not None:
                return

    def wait_all(self) -> None:
        for request_id in list(self.pending):
            self.wait(request_id)

    def _read(self) -> None:
        for raw in self.proc.stdout:
            try:
                event = json.loads(raw)
            except ValueError:
                print(f"!! not JSON on stdout: {raw!r}", flush=True)
                continue
            print(self._format(event), flush=True)
            if event.get("event") in TERMINAL and event.get("id") is not None:
                with self.lock:
                    waiter = self.pending.pop(str(event["id"]), None)
                if waiter:
                    waiter.set()
        code = self.proc.wait()
        print(f"-- worker exited ({code})", flush=True)
        with self.lock:
            for waiter in self.pending.values():
                waiter.set()
            self.pending.clear()

    def _format(self, e: dict) -> str:
        kind, rid = e.get("event"), e.get("id")
        if self.verbose:
            return f"← {json.dumps(e)}"
        if kind == "progress":
            preview = f"  preview {e['preview_path']}" if e.get("preview_path") else ""
            return f"← [{rid}] step {e['step']}/{e['of']}  {e['elapsed']:.1f}s{preview}"
        if kind == "download_progress":
            return f"← [{rid}] {e['bytes'] / 1e9:.2f} / {e['total'] / 1e9:.2f} GB"
        if kind == "done":
            return (
                f"← [{rid}] done {e['width']}x{e['height']} in {e['seconds']:.1f}s, seed {e['seed']}, "
                f"peak {e['peak_memory_gb']} GB\n   {e['path']}"
            )
        if kind == "models":
            rows = [f"   {m['key']:<24} {m['label']:<26} steps {m['default_steps']:<3} modes {','.join(m['modes'])}"
                    + "".join(f"\n      {c['repo']}  {c['bytes'] / 1e9:.1f} GB  cached={c['cached']}" for c in m["checkpoints"])
                    for m in e["models"]]  # fmt: skip
            return f"← [{rid}] models\n" + "\n".join(rows)
        return f"← {json.dumps(e)}"

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.reader.join(timeout=5)
        if self.log:
            self.log.close()


def _parser(name: str) -> argparse.ArgumentParser:
    return argparse.ArgumentParser(prog=name, exit_on_error=False, add_help=False)


def _size(text: str | None) -> tuple[int | None, int | None]:
    if not text:
        return None, None
    w, _, h = text.lower().partition("x")
    return int(w), int(h or w)


def _path(text: str | None) -> str | None:
    return str(Path(text).expanduser().resolve()) if text else None


def build(words: list[str], out_dir: Path) -> dict:
    cmd, args = words[0], words[1:]
    if cmd in ("hello", "models", "stats", "unload", "shutdown"):
        return {"cmd": cmd}
    if cmd == "download":
        p = _parser(cmd)
        p.add_argument("model")
        p.add_argument("--checkpoint")
        a = p.parse_args(args)
        return {"cmd": cmd, "model": a.model, "checkpoint": a.checkpoint}
    if cmd == "load":
        p = _parser(cmd)
        p.add_argument("model")
        p.add_argument("--checkpoint")
        p.add_argument("--low-ram", action="store_true")
        p.add_argument("--quantize", type=int)
        p.add_argument("--precision")
        a = p.parse_args(args)
        return {"cmd": cmd, "model": a.model, "checkpoint": a.checkpoint, "low_ram": a.low_ram,
                "quantize": a.quantize, "compute_precision": a.precision}  # fmt: skip
    if cmd in ("gen", "generate", "edit"):
        p = _parser(cmd)
        p.add_argument("prompt")
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--steps", type=int)
        p.add_argument("--size")
        p.add_argument("--guidance", type=float)
        p.add_argument("--negative")
        p.add_argument("--out")
        p.add_argument("--preview", type=int, default=0)
        if cmd == "edit":
            p.add_argument("--ref", action="append", required=True)
            p.add_argument("--mask")
            p.add_argument("--auto-mask")
            p.add_argument("--strength", type=float)
            p.add_argument("--resolution", type=int)
        else:
            p.add_argument("--init")
            p.add_argument("--image-strength", type=float)
        a = p.parse_args(args)
        seed = a.seed if a.seed is not None else int.from_bytes(os.urandom(4), "big")
        out = _path(a.out) or str(out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{seed}.png")
        width, height = _size(a.size)
        message = {"prompt": a.prompt, "seed": seed, "steps": a.steps, "guidance": a.guidance,
                   "negative_prompt": a.negative, "output_path": out, "preview_every": a.preview,
                   "width": width, "height": height}  # fmt: skip
        if cmd == "edit":
            return {"cmd": "edit", **message, "references": [_path(r) for r in a.ref], "mask_path": _path(a.mask),
                    "auto_mask": a.auto_mask, "strength": a.strength, "output_resolution": a.resolution}  # fmt: skip
        return {"cmd": "generate", **message, "init_image": _path(a.init), "image_strength": a.image_strength}
    raise ValueError(f"unknown command {cmd!r}; see the top of {Path(__file__).name}")


def run_line(worker: Worker, line: str, out_dir: Path, scripted: bool) -> bool:
    """Handle one command; False means stop."""
    line = line.strip()
    if not line or line.startswith("#"):
        return True
    background = line.endswith("&")
    line = line.rstrip("&").strip()
    if line in ("quit", "exit"):
        return False
    if line.startswith("{"):
        request_id = worker.send(json.loads(line))
    else:
        words = shlex.split(line)
        if words[0] == "sleep":
            time.sleep(float(words[1]))
            return True
        if words[0] == "wait":
            worker.wait_all()
            return True
        if words[0] == "cancel":
            target = words[1] if len(words) > 1 else worker.last_work
            if target is None:
                print("!! nothing to cancel", flush=True)
            else:
                worker.send({"cmd": "cancel", "target": target})
            return True
        request_id = worker.send(build(words, out_dir))
    if scripted and not background:
        worker.wait(request_id)
    return worker.proc.poll() is None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--commands", help="run these ';'-separated commands, then exit")
    ap.add_argument("--engine", choices=("mflux", "fake"), default="mflux")
    ap.add_argument("--python", default=str(ROOT / "worker" / ".venv" / "bin" / "python"))
    ap.add_argument("--log", help="write the worker's stderr here instead of the terminal")
    ap.add_argument("--out-dir", default="~/Pictures/Qwartz/repl", help="default folder for images")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every event as raw JSON")
    opts = ap.parse_args()

    out_dir = Path(opts.out_dir).expanduser().resolve()
    worker = Worker(opts.python, opts.engine, opts.log, opts.verbose)
    worker.wait(worker.send({"cmd": "hello"}))
    try:
        if opts.commands is not None:
            for line in opts.commands.split(";"):
                try:
                    if not run_line(worker, line, out_dir, scripted=True):
                        break
                except (ValueError, argparse.ArgumentError, IndexError) as error:
                    print(f"!! {error}", flush=True)
                    return 2
            worker.wait_all()
            return 0 if worker.proc.poll() in (None, 0) else 1
        scripted = not sys.stdin.isatty()
        if not scripted:
            import readline  # noqa: F401  (line editing and history for input())
        while True:
            try:
                line = input("" if scripted else "qwartz> ")
            except EOFError:
                break
            try:
                if not run_line(worker, line, out_dir, scripted):
                    break
            except (ValueError, argparse.ArgumentError, IndexError) as error:
                print(f"!! {error}", flush=True)
        worker.wait_all()
        return 0
    except KeyboardInterrupt:
        if worker.last_work and worker.proc.poll() is None:
            worker.send({"cmd": "cancel", "target": worker.last_work})
            worker.wait_all()
        return 130
    finally:
        worker.close()


if __name__ == "__main__":
    sys.exit(main())
