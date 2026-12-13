"""A stand-in hub helper for HubClientTests (standard library only).

The tests copy this file to `<temporary worker folder>/qwartz/hub.py`, next to an empty `qwartz/__init__.py`,
so `python -m qwartz.hub` runs it instead of the real helper: the working directory leads `sys.path`. It
answers the way a helper from another version of Qwartz might, in lines the app can't read:

- scan: a `scan` event whose `installed` is not a list, then exit 0;
- search: a line that isn't JSON, then a valid `done`, then exit 0;
- install: a valid `progress`, then an `installed` event without its `bytes`, then exit 0;
- whoami: a line that isn't JSON, then an `error` event (`network`), then exit 1;
- parse: only an event this app doesn't know (`parsed_v2`), then exit 0.

It reads no stdin and ignores every option.
"""

import json
import os
import sys


def main() -> int:
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    def line(text: str) -> None:
        out.write(text + "\n")
        out.flush()

    def event(kind: str, /, **fields) -> None:
        line(json.dumps({"event": kind, **fields}, ensure_ascii=False))

    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "scan":
        event("scan", installed="not a list", paused=[], builtin_image=[], chat_models=[], chat_unusable=[])
    elif command == "search":
        line("this is not json")
        event("done", count=0)
    elif command == "install":
        event("progress", done=1, total=2, bytes_per_s=0.0)
        event("installed", path="/models/x", name="x")
    elif command == "whoami":
        line("this is not json")
        event("error", code="network", message="Hugging Face couldn't be reached.")
        return 1
    elif command == "parse":
        event("parsed_v2", repo="a/b")
    else:
        print(f"stub_hub: no such command {command!r}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
