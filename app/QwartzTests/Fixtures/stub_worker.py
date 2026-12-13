"""A stand-in image worker for WorkerClientTests (standard library only).

The tests copy this file to `<temporary worker folder>/qwartz/__main__.py`, next to an empty
`qwartz/__init__.py`, so `python -m qwartz` runs it instead of the real worker: the working directory
leads `sys.path`. It speaks the envelope of docs/PROTOCOL.md and misbehaves on purpose:

- hello: a valid `ready`, with the real worker's fields (with `--stub-bad-ready`, one the app can't decode);
- models: a `models` event the app can't decode (a model without its fields);
- load: a `loaded` event the app can't decode;
- generate: a valid `done`, one second late;
- unload: a valid `unloaded`;
- stats and cancel: no answer at all;
- shutdown: `bye`, then exit.

At startup it writes `stub-env.json` into the working directory: its pid, the names of its environment
variables (never their values), and `HF_TOKEN` only when it is a test value starting with "stub-".
"""

import json
import os
import platform
import sys
import time


def write_environment_report() -> None:
    token = os.environ.get("HF_TOKEN")
    report = {
        "pid": os.getpid(),
        "keys": sorted(os.environ),
        "hf_token": token if token is None or token.startswith("stub-") else "<not a test value>",
    }
    with open("stub-env.json", "w", encoding="utf-8") as file:
        json.dump(report, file)


def main() -> int:
    # Keep the real stdout for protocol lines, as the worker does.
    sys.stdout.flush()
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def emit(request_id, event, **fields) -> None:
        line = json.dumps({"v": 1, "id": request_id, "event": event, **fields}, ensure_ascii=False)
        out.write(line.encode("utf-8") + b"\n")
        out.flush()

    bad_ready = "--stub-bad-ready" in sys.argv
    write_environment_report()
    for raw in sys.stdin.buffer:
        try:
            request = json.loads(raw)
        except ValueError:
            continue
        request_id, cmd = request.get("id"), request.get("cmd")
        print(f"stub worker: {cmd} {request_id}", file=sys.stderr, flush=True)
        if cmd == "hello":
            emit(
                request_id,
                "ready",
                protocol=1,
                pid="not a pid" if bad_ready else os.getpid(),
                role="image",
                families=["z_image"],
                engine="fake",
                mflux=None,
                mlx=None,
                python=platform.python_version(),
                chip="Stub Silicon",
                ram_gb=16,
                gpu_working_set_gb=12.0,
                models_dir=None,
            )
        elif cmd == "models":
            emit(request_id, "models", models=[{"bad": 1}])
        elif cmd == "load":
            emit(request_id, "loaded", model=1)
        elif cmd == "generate":
            time.sleep(1)
            emit(request_id, "done", path=request.get("output_path"), metadata_path=None, seconds=1.0)
        elif cmd == "unload":
            emit(request_id, "unloaded")
        elif cmd == "shutdown":
            emit(request_id, "bye")
            return 0
        # stats and cancel: never answered.
    return 0


if __name__ == "__main__":
    sys.exit(main())
