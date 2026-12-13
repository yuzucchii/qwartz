"""A stand-in image worker for WorkerClientTests (standard library only).

The tests copy this file to `<temporary worker folder>/qwartz/__main__.py`, next to an empty
`qwartz/__init__.py`, so `python -m qwartz` runs it instead of the real worker: the working directory
leads `sys.path`. It speaks the envelope of docs/PROTOCOL.md and misbehaves on purpose:

- hello: a valid `ready`, with the real worker's fields (with `--stub-bad-ready`, one the app can't decode);
- models: a `models` event the app can't decode (a model without its fields);
- load: a `loaded` event the app can't decode;
- download: a `download_progress` event the app can't decode, then it runs until cancelled. The cancel takes
  effect half a second later, as at a step boundary, and then it answers `cancelled`;
- generate: a valid `done`, one second late;
- edit: a `done` event the app can't decode, one second late;
- unload: a valid `unloaded`;
- stats: no answer at all (with `--stub-unknown-stats`, an event of a type the app doesn't know);
- cancel: no answer, as from the real worker;
- shutdown: `bye`, then exit.

While the download runs, other work commands get `error` with code `busy`, as from the real worker.

At startup it writes `stub-env.json` into the working directory: its pid, the names of its environment
variables (never their values), and `HF_TOKEN` only when it is a test value starting with "stub-".
"""

import json
import os
import platform
import sys
import threading
import time

WORK = {"download", "load", "unload", "generate", "edit"}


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
    out_lock = threading.Lock()

    def emit(request_id, event, **fields) -> None:
        line = json.dumps({"v": 1, "id": request_id, "event": event, **fields}, ensure_ascii=False)
        with out_lock:
            out.write(line.encode("utf-8") + b"\n")
            out.flush()

    # The download that runs until cancelled: its id and its cancel signal.
    running = {"id": None, "cancel": threading.Event()}

    def run_download(request_id, cancel: threading.Event) -> None:
        cancel.wait()
        time.sleep(0.5)
        running["id"] = None  # the next work is accepted before the terminal event (PROTOCOL.md)
        emit(request_id, "cancelled", at_step=None)

    bad_ready = "--stub-bad-ready" in sys.argv
    unknown_stats = "--stub-unknown-stats" in sys.argv
    write_environment_report()
    for raw in sys.stdin.buffer:
        try:
            request = json.loads(raw)
        except ValueError:
            continue
        request_id, cmd = request.get("id"), request.get("cmd")
        print(f"stub worker: {cmd} {request_id}", file=sys.stderr, flush=True)
        if cmd in WORK and running["id"] is not None:
            emit(request_id, "error", code="busy", message="Another job is running.")
        elif cmd == "hello":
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
        elif cmd == "download":
            emit(request_id, "download_progress", bytes="many", total=10)
            running["id"] = request_id
            running["cancel"] = threading.Event()
            threading.Thread(target=run_download, args=(request_id, running["cancel"]), daemon=True).start()
        elif cmd == "generate":
            time.sleep(1)
            emit(request_id, "done", path=request.get("output_path"), metadata_path=None, seconds=1.0)
        elif cmd == "edit":
            time.sleep(1)
            emit(request_id, "done", path=5, metadata_path=None, seconds=1.0)
        elif cmd == "unload":
            emit(request_id, "unloaded")
        elif cmd == "stats":
            if unknown_stats:
                emit(request_id, "surprise")
        elif cmd == "cancel":
            if request.get("target") is not None and request.get("target") == running["id"]:
                running["cancel"].set()
        elif cmd == "shutdown":
            emit(request_id, "bye")
            return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
