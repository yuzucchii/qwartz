"""A stand-in for `hf download` in the install tests (`QWARTZ_HF_COMMAND`). A script, not a test.

    fake_hf.py download REPO --revision SHA --local-dir DIR [--include P]… [--exclude P]… --format json

`FAKE_HF_PLAN` names a JSON file:

    {"files": {path: size}, "chunk": int, "delay": float,
     "fail": null | "gated" | "not_found" | "midway" | "local_entry",
     "source": folder or null, "log": file or null,
     "bars": null | "xet", "flush": int or null, "transfer_ratio": float}

`files` is the whole repo; the patterns pick from it with huggingface_hub's own filter, as `hf` does. A file already
in DIR at its size is skipped (hf skips finished files). Every other file grows as
`DIR/.cache/huggingface/download/<path>.<8 hex>.incomplete` (a new one each run: hf never resumes a partial file),
`chunk` bytes every `delay` seconds, and is then renamed into place beside a `.metadata` file (commit, etag, time),
as `hf download --local-dir` leaves them. Its bytes come from `source/<path>` when that exists, else filler.

What stderr shows depends on `bars`:

- null (the default): the fake's own bar, `\\rDownloading (incomplete total...): <done>B / <total>B` after each
  chunk, and the `.incomplete` grows chunk by chunk.
- `"xet"`: hf 1.33's two byte bars, as it draws them on a pipe (RECON §17). After each chunk, the transfer bar,
  `\\rDownloading bytes: <bar>| <n>B, <rate>  ESC[A`, whose `<n>` is the bytes received this run, unit-scaled like
  tqdm's (`16.3kB`, `305MB`, `1.23GB`), with no total; a chunk counts as `transfer_ratio` (default 1.0) times its
  size on the network, since xet compresses. The `.incomplete` grows only in flushes of `flush` bytes (default: the
  whole file, at its end), and each flush prints the reconstruction bar,
  `\\nReconstructing (incomplete total...):  45%|<bar>|  268MB /  600MB, <rate>  ESC[A`, whose total is the size of
  the files started so far.

- `fail: "gated"` or `"not_found"` prints hf's error line and exits 1 before writing anything. `"midway"` and
  `"local_entry"` exit 1 once half the bytes have come, leaving that file's `.incomplete` behind: `"midway"` with an
  error line of its own, `"local_entry"` with the line hf 1.33 really prints when a file's check fails from a
  connection error, a timeout or a Hub 5xx (`Error: Local entry not found. <cause>`, cli/_errors.py:88-92). Every
  error line is followed by hf's `Hint:` line.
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
MIDWAY_ERRORS = {
    "midway": "Connection reset by peer.",
    "local_entry": "Local entry not found. [Errno 8] nodename nor servname provided, or not known",
}
HINT = "Hint: set HF_DEBUG=1 as environment variable for full traceback.\n"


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
        _write(sys.stderr, f"Error: {ERRORS[fail]}\n{HINT}")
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
    bars = _XetBars(float(plan.get("transfer_ratio") or 1.0)) if plan.get("bars") == "xet" else None
    download = local_dir / ".cache" / "huggingface" / "download"
    done = 0
    for path in todo:
        content = _content(source, path, sizes[path])
        flush = max(1, int(plan.get("flush") or len(content) or 1)) if bars is not None else 1
        if bars is not None:
            bars.started(len(content))
        partial = download / f"{path}.{uuid.uuid4().hex[:8]}.incomplete"
        partial.parent.mkdir(parents=True, exist_ok=True)
        with open(partial, "wb") as f:
            written = 0
            for start in range(0, len(content), chunk):
                end = min(start + chunk, len(content))
                done += end - start
                if bars is None:
                    f.write(content[start:end])
                    f.flush()
                    written = end
                    _write(sys.stderr, f"\rDownloading (incomplete total...): {done}B / {total}B")
                else:
                    _write(sys.stderr, bars.received(end - start))
                    if end - written >= flush or end == len(content):
                        f.write(content[written:end])
                        f.flush()
                        _write(sys.stderr, bars.wrote(end - written))
                        written = end
                if fail in MIDWAY_ERRORS and done * 2 >= total:
                    _write(sys.stderr, f"\nError: {MIDWAY_ERRORS[fail]}\n{HINT}")
                    note("failed", reason=fail, path=path)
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


class _XetBars:
    """hf 1.33's transfer and reconstruction bars (`utils/_xet_progress_reporting.py:14-15`), as text."""

    def __init__(self, ratio: float):
        self.ratio = ratio
        self.began = time.monotonic()
        self.transferred = 0.0  # bytes received from the network this run
        self.reconstructed = 0  # bytes written to the .incomplete files this run
        self.planned = 0  # the sizes of the files started so far: the reconstruction bar's growing total

    def started(self, size: int) -> None:
        self.planned += size

    def received(self, n: int) -> str:
        self.transferred += n * self.ratio
        received = int(self.transferred)
        filled = min(10, 10 * received // max(1, self.planned))
        bar = "\u2588" * filled + " " * (10 - filled)
        return f"\rDownloading bytes: {bar}| {_sizeof(received):>5}B, {self._rate(received)}  \x1b[A"

    def wrote(self, n: int) -> str:
        self.reconstructed += n
        share = self.reconstructed / max(1, self.planned)
        filled = min(10, int(10 * share))
        bar = "\u2588" * filled + " " * (10 - filled)
        return (
            f"\nReconstructing (incomplete total...): {int(100 * share):3d}%|{bar}| "
            f"{_sizeof(self.reconstructed):>5}B / {_sizeof(self.planned):>5}B, {self._rate(self.reconstructed)}  \x1b[A"
        )

    def _rate(self, n: int) -> str:
        return f"{_sizeof(n / max(1e-6, time.monotonic() - self.began))}B/s"


def _sizeof(n: float) -> str:
    """tqdm's unit-scaled count (`format_sizeof`, powers of 1000), as hf's byte bars show it."""
    from tqdm import tqdm

    return tqdm.format_sizeof(n, divisor=1000)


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
