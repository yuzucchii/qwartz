"""Entry point: `python -m qwartz [--role image|chat] [--engine mflux|mlxlm|fake]`.

The app launches this with the venv's Python directly (never through a shell or uv). Protocol lines go
to the original stdout; everything else that writes to fd 1 (print, tqdm, C libraries) lands on stderr.
Requests are read from the original stdin; everything else that reads fd 0 or sys.stdin (input(), C
libraries) gets /dev/null. `--role image` (the default) runs mflux image models; `--role chat` runs mlx-lm
language models (docs/PROTOCOL.md: Transport, Chat worker).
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


def protect_stdin() -> BinaryIO:
    """Keep the real stdin for the protocol reader and point fd 0 and sys.stdin at /dev/null for everyone else.

    Library code may read stdin: transformers asks `[y/N]` with input() before it runs a model folder's own code.
    On the shared pipe that read would take requests, or block for good on the lock the reader thread holds while
    it waits in readline(). Now it gets end of file at once. Call this before any engine is imported."""
    protocol_fd = os.dup(0)  # not inheritable, so child processes don't get the request pipe either
    devnull_fd = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull_fd, 0)
    os.close(devnull_fd)
    sys.stdin = open(os.devnull, encoding="utf-8")
    return os.fdopen(protocol_fd, "rb")


# The engines each role runs; the first is the default. Any other pair is an argparse error (exit 2).
ROLE_ENGINES = {"image": ("mflux", "fake"), "chat": ("mlxlm", "fake")}
# The fake engines' pause: per image step, or per chat word.
FAKE_STEP_DELAYS = {"image": 0.05, "chat": 0.02}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qwartz",
        description="Qwartz worker: JSON Lines requests on stdin, events on stdout. "
        "The image role runs mflux image models; the chat role runs mlx-lm language models.",
    )
    parser.add_argument("--role", choices=tuple(ROLE_ENGINES), default="image")
    parser.add_argument(
        "--engine",
        choices=("mflux", "mlxlm", "fake"),
        default=None,
        help="image role: mflux (default) or fake; chat role: mlxlm (default) or fake",
    )
    parser.add_argument(
        "--fake-step-delay",
        type=float,
        default=None,
        help="fake engine: seconds per image step (default 0.05) or per chat word (default 0.02)",
    )
    parser.add_argument("--fake-noisy", action="store_true", help=argparse.SUPPRESS)  # tests: write junk to fd 1
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="custom models folder (default: $XDG_CONFIG_HOME/qwartz/models, else ~/.config/qwartz/models)",
    )
    parser.add_argument("--log-level", default=os.environ.get("QWARTZ_LOG_LEVEL", "INFO"))
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line, with the defaults that depend on the role filled in. A role and engine that don't go
    together exit with code 2, before anything is imported or sent."""
    parser = build_parser()
    args = parser.parse_args(argv)
    engines = ROLE_ENGINES[args.role]
    if args.engine is None:
        args.engine = engines[0]
    elif args.engine not in engines:
        parser.error(f"--engine {args.engine} can't run the {args.role} role; use {' or '.join(engines)}")
    if args.fake_step_delay is None:
        args.fake_step_delay = FAKE_STEP_DELAYS[args.role]
    return args


def create_engine(args: argparse.Namespace):
    if args.role == "chat":
        if args.engine == "fake":
            from qwartz.engine_chat_fake import FakeChatEngine

            return FakeChatEngine(step_delay=args.fake_step_delay)
        # The chat worker never downloads (PROTOCOL.md: Chat worker). The engine gives mlx-lm existing folders only;
        # offline mode also stops huggingface_hub and transformers from reaching the network behind that check.
        # Set before anything imports huggingface_hub, which reads it once.
        os.environ["HF_HUB_OFFLINE"] = "1"
        from qwartz.engine_mlxlm import MlxChatEngine

        return MlxChatEngine()
    if args.engine == "fake":
        from qwartz.engine_fake import FakeEngine

        return FakeEngine(step_delay=args.fake_step_delay, noisy=args.fake_noisy)
    from qwartz.engine_mflux import MfluxEngine

    return MfluxEngine()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    protocol_out = protect_stdout()
    protocol_in = protect_stdin()
    logging.basicConfig(
        stream=sys.stderr,
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    log = logging.getLogger("qwartz")
    from qwartz.server import Emitter, Server

    engine = create_engine(args)
    log.info("%s worker %d started with the %s engine", args.role, os.getpid(), engine.name)
    from qwartz.registry import default_models_dir

    models_dir = args.models_dir or default_models_dir()
    try:
        code = Server(engine, protocol_in, Emitter(protocol_out), models_dir=models_dir, role=args.role).run()
    except BaseException:  # a server bug or an engine failure outside a work item: never reach finalization
        log.exception("the worker loop failed; exiting with code 1")
        code = 1
    # The reader thread may still be blocked in readline() on the request pipe (after `shutdown` the app keeps
    # the pipe open). Normal interpreter shutdown can then abort on that stream's lock ("could not acquire lock
    # for <stdin> at interpreter shutdown", SIGABRT). Every event is already flushed, so flush the logs and leave.
    logging.shutdown()
    for stream in (sys.__stdout__, sys.stderr):
        if stream is not None:
            stream.flush()
    os._exit(code)


if __name__ == "__main__":
    sys.exit(main())
