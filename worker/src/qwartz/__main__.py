"""Entry point: `python -m qwartz [--engine mflux|fake]`.

The app launches this with the venv's Python directly (never through a shell or uv). Protocol lines go
to the original stdout; everything else that writes to fd 1 (print, tqdm, C libraries) lands on stderr.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import BinaryIO


def protect_stdout() -> BinaryIO:
    """Keep the real stdout for the protocol and point fd 1 at stderr for everyone else."""
    sys.stdout.flush()
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    # Python-level prints go through stderr's line-buffered wrapper, so they interleave with the logs
    # and are not lost in a block buffer when the worker exits with os._exit.
    sys.stdout = sys.stderr
    return os.fdopen(protocol_fd, "wb")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qwartz",
        description="Qwartz image-generation worker: JSON Lines requests on stdin, events on stdout.",
    )
    parser.add_argument("--engine", choices=("mflux", "fake"), default="mflux")
    parser.add_argument("--fake-step-delay", type=float, default=0.05, help="seconds per simulated step (fake engine)")
    parser.add_argument("--fake-noisy", action="store_true", help=argparse.SUPPRESS)  # tests: write junk to fd 1
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="custom models folder (default: $XDG_CONFIG_HOME/qwartz/models, else ~/.config/qwartz/models)",
    )
    parser.add_argument("--log-level", default=os.environ.get("QWARTZ_LOG_LEVEL", "INFO"))
    return parser


def create_engine(args: argparse.Namespace):
    if args.engine == "fake":
        from qwartz.engine_fake import FakeEngine

        return FakeEngine(step_delay=args.fake_step_delay, noisy=args.fake_noisy)
    from qwartz.engine_mflux import MfluxEngine

    return MfluxEngine()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    protocol_out = protect_stdout()
    logging.basicConfig(
        stream=sys.stderr,
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    from qwartz.server import Emitter, Server

    engine = create_engine(args)
    logging.getLogger("qwartz").info("worker %d started with the %s engine", os.getpid(), engine.name)
    from qwartz.registry import default_models_dir

    models_dir = args.models_dir or default_models_dir()
    code = Server(engine, sys.stdin.buffer, Emitter(protocol_out), models_dir=models_dir).run()
    # The reader thread may still be blocked in stdin.readline() (after `shutdown` the app keeps the pipe
    # open). Normal interpreter shutdown then aborts with "could not acquire lock for <stdin> at
    # interpreter shutdown" (SIGABRT). Every event is already flushed, so flush the logs and leave now.
    logging.shutdown()
    for stream in (sys.__stdout__, sys.stderr):
        if stream is not None:
            stream.flush()
    os._exit(code)


if __name__ == "__main__":
    sys.exit(main())
