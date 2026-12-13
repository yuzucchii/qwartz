"""A stand-in for `hf download` in the install tests (`QWARTZ_HF_COMMAND`). A script, not a test.

    fake_hf.py download REPO --revision SHA --local-dir DIR [--include P]… [--exclude P]… --format json

`FAKE_HF_PLAN` names a JSON file:

    {"files": {path: size}, "chunk": int, "delay": float, "fail": null | "gated" | "not_found" | "midway",
     "source": folder or null, "log": file or null}

`files` is the whole repo; the patterns pick from it with huggingface_hub's own filter, as `hf` does. A file already
in DIR at its size is skipped (hf resumes per file). Every other file grows as
`DIR/.cache/huggingface/download/<path>.<8 hex>.incomplete`, `chunk` bytes every `delay` seconds, with a tqdm-style
`\\rDownloading (incomplete total...): <done>B / <total>B` on stderr after each chunk, and is then renamed into
place beside a `.metadata` file (commit, etag, time), as `hf download --local-dir` leaves them. Its bytes come from
`source/<path>` when that exists, else filler.

- `fail: "gated"` or `"not_found"` prints hf's error line and exits 1 before writing anything; `"midway"` prints an
  error and exits 1 once half the bytes are written, leaving that file's `.incomplete` behind.
- SIGTERM exits 143 at once, leaving the current `.incomplete`, like a killed `hf`.
- At the end it prints `{"path": DIR}` on stdout, as `--format json` does.
- With `log` set, it appends one JSON line per step: `start` (pid, process group, argv, the environment's names and
  the progress settings' values, what the install lock and the record held, the `.incomplete` files already
  there), `skipped`, `wrote`, `terminated`, `failed` and `exit`, each with its time.

Writes to stdout and stderr ignore a reader that has gone: a fake `hf` that outlived its helper keeps going.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import uuid
from pathlib import Path

SHOWN_SETTINGS = ("TQDM_POSITION", "HF_HUB_DISABLE_PROGRESS_BARS", "HF_HUB_DISABLE_UPDATE_CHECK")
ERRORS = {
    "gated": "Access denied. This repository requires approval.",
    "not_found": "Repository not found.",
}


def main(argv: list[str]) -> int:
    plan = json.loads(Path(os.environ["FAKE_HF_PLAN"]).read_text())
    log_path = plan.get("log")

    def note(event: str, **fields) -> None:
        if log_path:
            line = json.dumps({"event": event, "pid": os.getpid(), "time": time.time(), **fields}) + "\n"
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(line)

    def terminated(signum, frame) -> None:
        note("terminated")
        os._exit(143)

    signal.signal(signal.SIGTERM, terminated)

    parser = argparse.ArgumentParser(prog="hf")
    parser.add_argument("command", choices=["download"])
    parser.add_argument("repo")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--local-dir", required=True)
    parser.add_argument("--include", action="append", default=[])
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--format", default="auto")
    args = parser.parse_args(argv)
    local_dir = Path(args.local_dir)
    note(
        "start",
        pgid=os.getpgrp(),
        argv=argv,
        env={"names": sorted(os.environ), "values": {k: os.environ.get(k) for k in SHOWN_SETTINGS}},
        lock=_read(local_dir / ".qwartz-install.lock"),
        record=_read(local_dir / ".qwartz-install.json"),
        incomplete=sorted(
            str(p.relative_to(local_dir)) for p in (local_dir / ".cache").rglob("*.incomplete") if p.is_file()
        ),
    )

    fail = plan.get("fail")
    if fail in ERRORS:
        _write(sys.stderr, f"Error: {ERRORS[fail]}\nset HF_DEBUG=1 as environment variable for full traceback.\n")
        note("failed", reason=fail)
        return 1

    from huggingface_hub.utils import filter_repo_objects

    sizes: dict[str, int] = plan["files"]
    wanted = sorted(
        filter_repo_objects(sizes, allow_patterns=args.include or None, ignore_patterns=args.exclude or None)
    )
    todo = []
    for path in wanted:
        target = local_dir / path
        if target.is_file() and target.stat().st_size == sizes[path]:
            note("skipped", path=path)
        else:
            todo.append(path)
    total = sum(sizes[path] for path in todo)
    chunk = max(1, int(plan.get("chunk") or 65536))
    delay = float(plan.get("delay") or 0.0)
    source = Path(plan["source"]) if plan.get("source") else None
    download = local_dir / ".cache" / "huggingface" / "download"
    done = 0
    for path in todo:
        content = _content(source, path, sizes[path])
        partial = download / f"{path}.{uuid.uuid4().hex[:8]}.incomplete"
        partial.parent.mkdir(parents=True, exist_ok=True)
        with open(partial, "wb") as f:
            for start in range(0, len(content), chunk):
                piece = content[start : start + chunk]
                f.write(piece)
                f.flush()
                done += len(piece)
                _write(sys.stderr, f"\rDownloading (incomplete total...): {done}B / {total}B")
                if fail == "midway" and done * 2 >= total:
                    _write(sys.stderr, "\nError: Connection reset by peer.\n")
                    note("failed", reason="midway", path=path)
                    return 1
                if delay:
                    time.sleep(delay)
        target = local_dir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(partial, target)
        metadata = download / f"{path}.metadata"
        metadata.write_text(f'{args.revision}\n"fake-etag"\n{time.time()}\n')
        note("wrote", path=path)
    _write(sys.stderr, "\n")
    _write(sys.stdout, json.dumps({"path": str(local_dir.resolve())}) + "\n")
    note("exit", code=0)
    return 0


def _content(source: Path | None, path: str, size: int) -> bytes:
    if source is not None and (source / path).is_file():
        data = (source / path).read_bytes()
        if len(data) != size:
            raise SystemExit(f"fake_hf: {path} is {len(data)} bytes in the source, not {size}")
        return data
    return (b"weights-" * (size // 8 + 1))[:size]


def _read(path: Path) -> str | None:
    try:
        return path.read_text()
    except OSError:
        return None


def _write(stream, text: str) -> None:
    try:
        stream.write(text)
        stream.flush()
    except (OSError, ValueError):  # the helper that read this pipe has gone
        pass


if __name__ == "__main__":
    code = main(sys.argv[1:])
    for stream in (sys.stdout, sys.stderr):
        _write(stream, "")
    os._exit(code)  # no exit-time flush that a closed pipe would turn into status 120
