"""The hub helper: `python -m qwartz.hub [--fake FIXTURES_DIR] <command> [options]` (docs/PROTOCOL.md, Hub helper).

One short-lived process per call feeds the Models screen and the Chat screen's model list: `scan` lists the models
folder, `search` and `inspect` ask Hugging Face, `whoami` names the signed-in account, `parse` reads a pasted
repo id, link or `hf download` line, and `install` (qwartz.hub_install) fetches a repo into the models folder with
`hf download`. Each stdout line is one JSON event; logs go to stderr; the exit status is 0, or 1 after an `error`
event, or 2 for a usage error (argparse's message on stderr, no event).

The helper never imports mlx, mflux or mlx-lm, and never shows a token: not in an event, a log line or an error.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import re
import shlex
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, Protocol
from urllib.parse import quote, urlsplit

import httpx
from huggingface_hub import constants as hf_constants
from huggingface_hub import get_token, hf_hub_url
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    OfflineModeIsEnabled,
    RemoteEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from huggingface_hub.utils import build_hf_headers, filter_repo_objects, get_session, hf_raise_for_status

from qwartz import catalog, downloads, registry
from qwartz.catalog import RepoFile, RepoMeta, classify_repo, fit_label, inspect_folder

log = logging.getLogger("qwartz.hub")

INSTALL_LOCK = ".qwartz-install.lock"  # held by a running install (PROTOCOL, install, "The install lock")
STAGING_PREFIX = ".installing-"  # an install in progress or paused: <models>/.installing-<name>
ALWAYS_EXCLUDED = "*.py"  # mlx-lm never runs a repo's code, so install never fetches it
SMALL_FILE_LIMIT = 5 * 1024 * 1024  # config.json and the index only; never written into the HF cache
WORKING_SET_SHARE = 0.74  # mlx's recommended working set as a share of RAM, when the app doesn't pass it
MLX_GROUP_SIZE = 64  # mlx-lm's default quantization group size

# One Hub list call (PROTOCOL, search): the fields RepoMeta reads, and the Hub's names for the sort orders.
SEARCH_EXPAND = (
    "downloads", "likes", "lastModified", "library_name", "pipeline_tag", "tags", "gated", "safetensors", "config",
)  # fmt: skip
HUB_SORT = {"downloads": "downloads", "likes": "likes", "updated": "lastModified", "trending": "trendingScore"}
KINDS_SHOWN = {"any": None, "chat": frozenset({"chat", "check"}), "image": frozenset({"image", "check"})}

# Error codes (PROTOCOL, "Errors (hub helper)").
BAD_REQUEST = "bad_request"
NOT_FOUND = "not_found"
GATED = "gated"
NETWORK = "network"
DISK_FULL = "disk_full"
ALREADY_INSTALLED = "already_installed"
UNSUPPORTED = "unsupported"
DOWNLOAD_FAILED = "download_failed"
INTERNAL = "internal"


class HubError(Exception):
    """A failure the app shows as is: one of the PROTOCOL codes and a message written for the user."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def repo_not_found(repo: str) -> HubError:
    message = f"There is no model {repo} on Hugging Face, or it is private and this account can't see it."
    return HubError(NOT_FOUND, message)


def revision_not_found(repo: str, revision: str | None) -> HubError:
    return HubError(NOT_FOUND, f"{repo} has no revision {revision!r} on Hugging Face.")


def access_denied(repo: str) -> HubError:
    return HubError(
        GATED,
        f"Access denied. {repo} requires approval: ask for access at https://huggingface.co/{repo}, "
        "then try again signed in with that account.",
    )


# Backends ---------------------------------------------------------------------------------------------------------


class HubBackend(Protocol):
    """What the commands need from Hugging Face. Failures raise HubError."""

    def list_models(self, search: str, sort: str, limit: int) -> list[dict]:
        """Raw `/api/models` items for repos tagged mlx whose id contains `search`, in the Hub's order."""

    def model_info(self, repo: str, revision: str | None) -> dict:
        """The raw `/api/models/<repo>[/revision/<rev>]` answer, with the commit it resolved to as `sha`."""

    def tree(self, repo: str, sha: str) -> list[RepoFile]:
        """Every file at the commit, with exact sizes."""

    def small_file(self, repo: str, sha: str, path: str) -> dict | None:
        """A JSON file of at most SMALL_FILE_LIMIT bytes, or None when it is missing, bigger, or not a JSON object."""

    def whoami(self) -> dict | None:
        """The account the token belongs to, or None when there is no token or the Hub rejects it."""


class HttpBackend:
    """Hugging Face over HTTPS, through huggingface_hub's shared client (`get_session`), its headers
    (`build_hf_headers`, which carry the token: HF_TOKEN, else the `hf auth login` file) and its error types
    (`hf_raise_for_status`). The requests are the ones HfApi makes for list_models, model_info, list_repo_tree and
    whoami, sent here directly for two reasons: HfApi's run without a timeout, and list_models turns the answer
    into ModelInfo objects that drop fields `RepoMeta.from_api` reads."""

    TIMEOUT = httpx.Timeout(30.0, connect=10.0)
    MAX_TREE_PAGES = 1000

    def __init__(self, endpoint: str | None = None):
        self.endpoint = (endpoint or hf_constants.ENDPOINT).rstrip("/")

    def list_models(self, search: str, sort: str, limit: int) -> list[dict]:
        params: dict = {"filter": "mlx", "sort": HUB_SORT[sort], "limit": limit, "expand": list(SEARCH_EXPAND)}
        if search:
            params["search"] = search
        items = self._get(f"{self.endpoint}/api/models", params).json()
        if not isinstance(items, list):
            raise HubError(INTERNAL, "Hugging Face answered the search with something other than a list.")
        return [item for item in items if isinstance(item, dict)][:limit]

    def model_info(self, repo: str, revision: str | None) -> dict:
        url = f"{self.endpoint}/api/models/{repo}"
        if revision:
            url += f"/revision/{quote(revision, safe='')}"
        info = self._get(url, repo=repo, revision=revision).json()
        if not isinstance(info, dict):
            raise HubError(INTERNAL, f"Hugging Face answered with something other than {repo}'s details.")
        return info

    def tree(self, repo: str, sha: str) -> list[RepoFile]:
        url: str | None = f"{self.endpoint}/api/models/{repo}/tree/{quote(sha, safe='')}"
        params: dict | None = {"recursive": "true"}
        files: list[RepoFile] = []
        for _ in range(self.MAX_TREE_PAGES):
            if url is None:
                return files
            response = self._get(url, params, repo=repo, revision=sha)
            for item in response.json():
                if isinstance(item, dict) and item.get("type") == "file" and isinstance(item.get("path"), str):
                    size = item.get("size")
                    files.append(RepoFile(item["path"], size if isinstance(size, int) and size >= 0 else 0))
            url, params = response.links.get("next", {}).get("url"), None  # the next link carries the query
        raise HubError(INTERNAL, f"{repo} lists more files than Qwartz can read.")

    def small_file(self, repo: str, sha: str, path: str) -> dict | None:
        url = hf_hub_url(repo, path, revision=sha, endpoint=self.endpoint)
        try:
            with get_session().stream("GET", url, headers=build_hf_headers(), timeout=self.TIMEOUT) as response:
                if response.status_code >= 400:
                    response.read()
                    hf_raise_for_status(response)
                declared = response.headers.get("content-length", "")
                if declared.isdigit() and int(declared) > SMALL_FILE_LIMIT:
                    return None
                data = bytearray()
                for chunk in response.iter_bytes():
                    data += chunk
                    if len(data) > SMALL_FILE_LIMIT:
                        return None
        except RemoteEntryNotFoundError:
            return None
        except Exception as e:
            raise translate(e, repo, sha) from e
        try:
            value = json.loads(data)
        except (ValueError, RecursionError):
            return None
        return value if isinstance(value, dict) else None

    def whoami(self) -> dict | None:
        try:
            response = get_session().get(
                f"{self.endpoint}/api/whoami-v2", headers=build_hf_headers(), timeout=self.TIMEOUT
            )
            if response.status_code == 401:  # no token, or one the Hub rejects
                return None
            hf_raise_for_status(response)
        except Exception as e:
            raise translate(e) from e
        info = response.json()
        return info if isinstance(info, dict) else None

    def _get(self, url: str, params: dict | None = None, repo: str | None = None, revision: str | None = None):
        try:
            response = get_session().get(url, params=params, headers=build_hf_headers(), timeout=self.TIMEOUT)
            hf_raise_for_status(response)
        except Exception as e:
            raise translate(e, repo, revision) from e
        return response


def translate(e: Exception, repo: str | None = None, revision: str | None = None) -> Exception:
    """A huggingface_hub or httpx failure as a HubError (PROTOCOL codes). Anything unexpected comes back as is,
    and main() reports it as `internal`."""
    if isinstance(e, HubError):
        return e
    if repo is not None:  # these name the repo; without one (search, whoami) they fall to the status below
        if isinstance(e, GatedRepoError):  # a subclass of RepositoryNotFoundError: first
            return access_denied(repo)
        if isinstance(e, RevisionNotFoundError):
            return revision_not_found(repo, revision)
        if isinstance(e, RepositoryNotFoundError):  # a private repo without access looks the same (HTTP 401)
            return repo_not_found(repo)
    if isinstance(e, HfHubHTTPError):
        status = e.response.status_code if e.response is not None else None
        if status in (401, 403):
            refused = f"refused access to {repo}" if repo else "rejected the token"
            return HubError(
                GATED,
                f"Hugging Face {refused} (HTTP {status}). Check the token in Settings, "
                "or sign in again with hf auth login.",
            )
        if status == 404:
            return repo_not_found(repo) if repo else HubError(NOT_FOUND, "Hugging Face couldn't find that.")
        if status is not None and (status == 429 or status >= 500):
            return HubError(NETWORK, f"Hugging Face answered with an error (HTTP {status}). Try again in a minute.")
        return HubError(INTERNAL, f"Hugging Face answered with an error (HTTP {status}).")
    if isinstance(e, OfflineModeIsEnabled):
        return HubError(NETWORK, "Hugging Face is switched off here (HF_HUB_OFFLINE is set).")
    if isinstance(e, httpx.TransportError):
        log.warning("Hugging Face unreachable: %s", type(e).__name__)
        return HubError(NETWORK, "Hugging Face couldn't be reached. Check the internet connection, then try again.")
    return e


class FixtureBackend:
    """Recorded answers instead of the network, for tests (`--fake DIR`). Each repo is a folder `<org>--<name>`
    holding its `/api/models/<repo>?blobs=true` answer as info.json, and small files under `files/`; a synthetic
    whoami.json sits at the top. Search keeps the repos tagged mlx whose id contains the query, as the Hub does."""

    def __init__(self, root: Path):
        self.root = root

    def list_models(self, search: str, sort: str, limit: int) -> list[dict]:
        key = HUB_SORT[sort]
        hits = [
            info
            for _, info in self._repos()
            if "mlx" in (info.get("tags") or ()) and search.casefold() in info["id"].casefold()
        ]
        hits.sort(key=lambda info: (info.get(key) is not None, info.get(key) or 0), reverse=True)
        # A list item carries only the id and the expanded fields.
        return [
            {"_id": info.get("_id"), "id": info["id"], **{k: info[k] for k in SEARCH_EXPAND if k in info}}
            for info in hits[:limit]
        ]

    def model_info(self, repo: str, revision: str | None) -> dict:
        _, info = self._find(repo)
        if revision not in (None, "main", info.get("sha")):
            raise revision_not_found(info["id"], revision)
        return dict(info)

    def tree(self, repo: str, sha: str) -> list[RepoFile]:
        _, info = self._find(repo)
        if sha != info.get("sha"):
            raise revision_not_found(info["id"], sha)
        return [
            RepoFile(s["rfilename"], s["size"] if isinstance(s.get("size"), int) else 0)
            for s in info.get("siblings") or ()
            if isinstance(s, dict) and isinstance(s.get("rfilename"), str)
        ]

    def small_file(self, repo: str, sha: str, path: str) -> dict | None:
        folder, _ = self._find(repo)
        if path.startswith("/") or ".." in path.split("/"):
            return None
        value = _read_json(folder / "files" / path)
        return value if isinstance(value, dict) else None

    def whoami(self) -> dict | None:
        value = _read_json(self.root / "whoami.json")
        return value if isinstance(value, dict) else None

    def _repos(self) -> list[tuple[Path, dict]]:
        try:
            folders = sorted(p for p in self.root.iterdir() if p.is_dir())
        except OSError:
            return []
        repos = []
        for folder in folders:
            info = _read_json(folder / "info.json")
            if isinstance(info, dict) and isinstance(info.get("id"), str):
                repos.append((folder, info))
        return repos

    def _find(self, repo: str) -> tuple[Path, dict]:
        for folder, info in self._repos():
            if info["id"].casefold() == repo.casefold():
                return folder, info
        raise repo_not_found(repo)


# Repo ids, folder names and the hf download line ------------------------------------------------------------------

REPO_PART = re.compile(r"[A-Za-z0-9_](?:[A-Za-z0-9_.-]{0,94}[A-Za-z0-9_])?")
COMMIT = re.compile(r"[0-9a-f]{40}")


def is_repo_id(text: str) -> bool:
    """`org/name` as the Hub allows it (huggingface_hub `validate_repo_id`), with the namespace required."""
    parts = text.split("/")
    return (
        len(parts) == 2
        and all(REPO_PART.fullmatch(part) for part in parts)
        and "--" not in text
        and ".." not in text
        and not text.endswith(".git")
    )


def folder_name_for(
    repo: str, models_dir: Path, sha: str | None = None, name: str | None = None, also: Sequence[str] = ()
) -> str:
    """The folder a repo installs to in `models_dir`: `name` (by default the repo's name), or `<name>--<author>`
    when another repo has taken the name (PROTOCOL, install, Arguments). A record naming one of the ids in `also`
    counts as this repo's too: the id an install was asked for, when the Hub redirected it (a renamed repo).

    A folder of that name decides first: its complete-or-not install record; without one, a commit `hf download`
    recorded (`.cache/huggingface`) that isn't `sha` means another repo. A folder with neither is taken to hold this
    one, so install then reports it as already installed. Without such a folder, `.installing-<name>` decides: only a
    paused install of this repo (at any commit, so install can resume it or refuse it) leaves the name free. One of
    another repo, one without a readable record and anything that isn't a folder take it."""
    author, repo_name = repo.split("/", 1)
    name = name or repo_name
    existing = models_dir / name
    if os.path.lexists(existing):
        record = catalog.read_install_record(existing)
        if record is not None:
            same = _names_repo(record, repo, also)
        else:
            commit = catalog.download_commit(existing)
            same = commit is None or sha is None or commit == sha
        return name if same else f"{name}--{author}"
    staging = models_dir / f"{STAGING_PREFIX}{name}"
    if not os.path.lexists(staging):
        return name
    if staging.is_symlink() or not staging.is_dir():
        return f"{name}--{author}"
    record = catalog.read_install_record(staging)
    return name if record is not None and _names_repo(record, repo, also) else f"{name}--{author}"


def _names_repo(record: dict, repo: str, also: Sequence[str] = ()) -> bool:
    """The install record is for `repo` or one of the ids in `also` (repo ids are compared without case, as the
    Hub does)."""
    recorded = record.get("repo")
    return isinstance(recorded, str) and recorded.casefold() in {r.casefold() for r in (repo, *also)}


def planned_files(files: Iterable[RepoFile], include: Sequence[str], exclude: Sequence[str]) -> list[RepoFile]:
    """What `hf download --include … --exclude …` fetches, by huggingface_hub's own filter (`*` crosses folders,
    a trailing `/` means the folder), less `*.py`. Sorted by path."""
    ignore = [*exclude, *([] if ALWAYS_EXCLUDED in exclude else [ALWAYS_EXCLUDED])]
    kept = filter_repo_objects(
        files, allow_patterns=list(include) or None, ignore_patterns=ignore, key=lambda f: f.path
    )
    return sorted(kept, key=lambda f: f.path)


def hf_command_line(
    repo: str, sha: str, include: Sequence[str], exclude: Sequence[str], local_dir: Path | str
) -> list[str]:
    """The `hf` arguments for an install: `download R --revision SHA [--include P]… [--exclude P]… --exclude *.py
    --local-dir DIR`. Install runs them after `<python> -m huggingface_hub.cli.hf` with `--format json`."""
    argv = ["download", repo, "--revision", sha]
    for pattern in include:
        argv += ["--include", pattern]
    for pattern in exclude:
        argv += ["--exclude", pattern]
    if ALWAYS_EXCLUDED not in exclude:
        argv += ["--exclude", ALWAYS_EXCLUDED]
    return [*argv, "--local-dir", str(local_dir)]


QUOTED_OPTIONS = frozenset({"--include", "--exclude", "--local-dir"})


def command_text(argv: Sequence[str]) -> str:
    """The line the user sees and can copy: `hf` and the arguments, with every pattern and the folder in single
    quotes (POSIX shell quoting), so it pastes into a shell as is."""
    words = ["hf"]
    for i, word in enumerate(argv):
        words.append(_single_quoted(word) if i > 0 and argv[i - 1] in QUOTED_OPTIONS else word)
    return " ".join(words)


def _single_quoted(text: str) -> str:
    return "'" + text.replace("'", "'\"'\"'") + "'"


# scan -------------------------------------------------------------------------------------------------------------


def scan(models_dir: Path) -> dict:
    """Everything in the models folder, with no network (PROTOCOL, scan): its model folders (`installed`), the
    installs in progress or paused (`paused`), the built-in image models' cache state and the chat models."""
    image_specs, image_unusable = registry.scan_custom(models_dir)
    chat_specs, chat_unusable = registry.scan_chat(models_dir)
    context = _ScanContext(
        usable_images={spec.key.removeprefix(registry.CUSTOM_PREFIX) for spec in image_specs},
        image_problems={entry.name: entry.problem for entry in image_unusable},
        chat_problems={entry.name: entry.problem for entry in chat_unusable},
    )
    installed: list[dict] = []
    paused: list[dict] = []
    for entry in _entries(models_dir):
        try:
            if entry.name.startswith(STAGING_PREFIX):
                item = _paused(entry)
                if item is not None:
                    paused.append(item)
            elif not entry.name.startswith("."):
                item = _installed(entry, context)
                if item is not None:
                    installed.append(item)
        except Exception as e:  # one odd entry must never take the whole list down
            log.exception("scanning %s", entry)
            if not entry.name.startswith("."):
                installed.append(_unreadable(entry, f"Qwartz couldn't check this folder: {e}."))
    return {
        "installed": installed,
        "paused": paused,
        "builtin_image": [
            {
                "key": key,
                "label": spec.label,
                "repo": spec.checkpoints[0].repo,
                "bytes": spec.checkpoints[0].size_bytes,
                "cached": downloads.is_complete(spec.checkpoints[0].repo, spec.checkpoints[0].revision),
            }
            for key, spec in registry.MODELS.items()
        ],
        "chat_models": [{**spec.to_json(), "installed": spec.path is not None} for spec in chat_specs],
        "chat_unusable": [entry.to_json() for entry in chat_unusable],
    }


@dataclass(frozen=True)
class _ScanContext:
    usable_images: set[str]  # entry names the image scan can run
    image_problems: dict[str, str]  # entry name → why the image scan can't
    chat_problems: dict[str, str]  # entry name → why the chat scan can't


def _entries(models_dir: Path) -> list[Path]:
    try:
        return sorted(models_dir.iterdir(), key=lambda e: e.name.lower())
    except OSError:  # missing or unreadable: nothing installed
        return []


def _installed(entry: Path, context: _ScanContext) -> dict | None:
    """One `installed` item, or None for a file (or a link to one)."""
    symlink = entry.is_symlink()
    if os.path.isfile(entry) or (not symlink and not entry.is_dir()):
        return None
    info = inspect_folder(entry)
    record = info.record if info.record is not None and info.record.get("status") == "complete" else None
    repo = _text(record.get("repo")) if record is not None else None
    sha = _text(record.get("sha")) if record is not None else None
    builtin = None
    if info.kind == "chat":
        builtin, _ = registry.builtin_chat_key(entry, info)
        if builtin is not None and repo is None:  # matched by its name and commit
            repo, sha = registry.CHAT_MODELS[builtin].repo, registry.CHAT_MODELS[builtin].revision
        problem = context.chat_problems.get(entry.name) or info.problem
        label = registry.CHAT_MODELS[builtin].label if builtin is not None else None
    else:
        builtin = _builtin_image_key(repo)
        if entry.name in context.usable_images:
            problem = None
        else:
            problem = context.image_problems.get(entry.name) or info.problem or "Qwartz can't use this folder."
        label = registry.MODELS[builtin].label if builtin is not None else None
    return {
        "name": entry.name,
        "path": str(entry),
        "kind": info.kind,
        "usable": problem is None,
        "problem": problem,
        "size_bytes": info.size_bytes,
        "symlink": symlink,
        "installed_by_qwartz": record is not None,
        "repo": repo,
        "sha": sha,
        "builtin": builtin,
        "label": label or registry.toml_label(entry) or entry.name,
    }


def _unreadable(entry: Path, problem: str) -> dict:
    return {
        "name": entry.name, "path": str(entry), "kind": "unknown", "usable": False, "problem": problem,
        "size_bytes": 0, "symlink": entry.is_symlink(), "installed_by_qwartz": False, "repo": None, "sha": None,
        "builtin": None, "label": entry.name,
    }  # fmt: skip


def _builtin_image_key(repo: str | None) -> str | None:
    if repo is None:
        return None
    for key, spec in registry.MODELS.items():
        if any(c.repo.casefold() == repo.casefold() for c in spec.checkpoints):
            return key
    return None


def _paused(entry: Path) -> dict | None:
    """One `paused` item for a staging folder, or None for anything else that starts with `.installing-`."""
    name = entry.name.removeprefix(STAGING_PREFIX)
    if not name or entry.is_symlink() or not entry.is_dir():
        return None
    record = catalog.read_install_record(entry)
    planned = _planned_sizes(record)
    return {
        "name": name,
        "path": str(entry),
        "repo": _text(record.get("repo")) if record is not None else None,
        "sha": _text(record.get("sha")) if record is not None else None,
        "done_bytes": sum(size for path, size in planned.items() if _file_size(entry / path) == size),
        "total_bytes": sum(planned.values()),
        "pid_alive": catalog.lock_held(entry / INSTALL_LOCK),
    }


def _planned_sizes(record: dict | None) -> dict[str, int]:
    """The record's `files` (path → size), keeping only relative paths inside the folder."""
    files = record.get("files") if record is not None else None
    if not isinstance(files, dict):
        return {}
    return {
        path: size
        for path, size in files.items()
        if isinstance(path, str)
        and path
        and not path.startswith("/")
        and ".." not in path.split("/")
        and isinstance(size, int)
        and not isinstance(size, bool)
        and size >= 0
    }


def _file_size(path: Path) -> int | None:
    try:
        return path.stat().st_size if path.is_file() else None
    except OSError:
        return None


# search and inspect -----------------------------------------------------------------------------------------------


def search_result(item: dict, ram_bytes: int | None, working_set_bytes: int | None) -> dict | None:
    """One `result` from one list item, or None for an item without an id."""
    try:
        meta = RepoMeta.from_api(item)
    except ValueError:
        log.warning("a search result without an id")
        return None
    classification = classify_repo(meta)
    size = estimate_bytes(meta)
    return {
        "repo": meta.repo,
        "downloads": meta.downloads,
        "likes": meta.likes,
        "last_modified": meta.last_modified,
        "library": meta.library,
        "pipeline_tag": meta.pipeline_tag,
        "gated": meta.gated,
        "params": meta.params,
        "bytes": size,
        "fit": _fit(classification, size, ram_bytes, working_set_bytes),
        "classification": classification.to_json(),
    }


def estimate_bytes(meta: RepoMeta) -> int | None:
    """The weights' size from the Hub's per-dtype parameter counts (PROTOCOL, Result): `U32` × (bits / 8 +
    4 / group size), which counts the packed weights and a 16-bit scale and bias per group, plus `BF16` and `F16`
    × 2, plus `F32` × 4. None without counts, with `U32` and no known bits, or with any other dtype."""
    counts = meta.dtypes
    if not counts:
        return None
    total = 0
    for dtype, count in counts.items():
        if dtype == "U32":
            bits, group = _quantization(meta)
            if bits is None:
                return None
            total += count * (bits * group + 32) // (8 * group)
        elif dtype in ("BF16", "F16"):
            total += 2 * count
        elif dtype == "F32":
            total += 4 * count
        else:
            return None
    return total


def _quantization(meta: RepoMeta) -> tuple[int | None, int]:
    """(bits, group size): from the config's `quantization` or `quantization_config` (top level or under
    `text_config`, as mlx-lm reads it); bits not there come from "<n>bit" in the repo name; the group defaults
    to mlx-lm's 64."""
    config = meta.config if isinstance(meta.config, dict) else {}
    text_config = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    bits = group = None
    sources = (config.get("quantization"), config.get("quantization_config"), text_config.get("quantization_config"))
    for settings in sources:
        if isinstance(settings, dict):
            bits = bits or _int_in(settings.get("bits"), 1, 16)
            group = group or _int_in(settings.get("group_size"), 1, 1 << 16)
    if bits is None:
        bits = catalog.bits_from_name(meta.repo.rsplit("/", 1)[-1])
    return bits, group or MLX_GROUP_SIZE


def _fit(classification: catalog.Classification, weight_bytes: int | None, ram: int | None, working_set: int | None):
    if ram is None or working_set is None:
        return None
    base = classification.base
    peak = registry.MODELS[base].peak_gb if classification.kind == "image" and base in registry.MODELS else None
    return fit_label(classification.kind, weight_bytes, ram, working_set, peak)


@dataclass(frozen=True)
class Resolved:
    """A repo at one commit, as install would fetch it: the planned files and their definitive classification."""

    meta: RepoMeta  # with the commit, the planned files, config.json and the index; `repo` is the Hub's spelling
    sha: str
    files: list[RepoFile]
    classification: catalog.Classification


@dataclass(frozen=True)
class Commit:
    """A repo at the commit a revision is at, before any file is looked at."""

    info: dict  # the model info answer
    repo: str  # the Hub's spelling of the id
    sha: str


def resolve_commit(backend: HubBackend, repo: str, revision: str | None) -> Commit:
    """The commit a revision is at, and the Hub's own spelling of the id (ids are matched without case, and a
    renamed repo redirects)."""
    if not is_repo_id(repo):
        raise HubError(BAD_REQUEST, f"{repo!r} isn't a repo id like org/name.")
    info = backend.model_info(repo, revision)
    sha = info.get("sha")
    if not isinstance(sha, str) or not COMMIT.fullmatch(sha):
        raise HubError(INTERNAL, f"Hugging Face didn't say which commit {repo} is at.")
    named = info.get("id")
    return Commit(info, named if isinstance(named, str) and is_repo_id(named) else repo, sha)


def resolve_repo(
    backend: HubBackend, repo: str, revision: str | None, include: Sequence[str], exclude: Sequence[str]
) -> Resolved:
    """The commit a revision is at, the files `hf download` would fetch there (the patterns and `*.py` applied),
    and the classification of exactly those files (PROTOCOL, inspect; install, Order 1)."""
    return resolve_files(backend, resolve_commit(backend, repo, revision), include, exclude)


def resolve_files(backend: HubBackend, commit: Commit, include: Sequence[str], exclude: Sequence[str]) -> Resolved:
    """The files `hf download` would fetch at `commit` (the patterns and `*.py` applied), and the classification of
    exactly those files."""
    info, repo, sha = commit.info, commit.repo, commit.sha
    files = planned_files(backend.tree(repo, sha), include, exclude)
    names = {f.path for f in files}

    def fetched(path: str) -> dict | None:
        return backend.small_file(repo, sha, path) if path in names else None

    meta = replace(
        RepoMeta.from_api({**info, "id": repo}),
        sha=sha,
        files=tuple(files),
        config=fetched("config.json"),
        index=fetched("model.safetensors.index.json"),
    )
    return Resolved(meta, sha, files, classify_repo(meta))


def inspect_repo(
    backend: HubBackend,
    repo: str,
    revision: str | None,
    include: Sequence[str],
    exclude: Sequence[str],
    models_dir: Path,
    ram_bytes: int | None,
    working_set_bytes: int | None,
) -> dict:
    """The `inspection` of a repo at a revision (PROTOCOL, inspect): its commit, the files install would fetch,
    the definitive classification of those files, the folder, the fit and the exact command."""
    resolved = resolve_repo(backend, repo, revision, include, exclude)
    meta, sha, files, classification = resolved.meta, resolved.sha, resolved.files, resolved.classification
    folder_name = folder_name_for(meta.repo, models_dir, sha)
    weights = sum(f.size for f in files if f.path.endswith(".safetensors"))
    return {
        "repo": meta.repo,
        "sha": sha,
        "classification": classification.to_json(),
        "files": [{"path": f.path, "size": f.size} for f in files],
        "total_bytes": sum(f.size for f in files),
        "folder_name": folder_name,
        "fit": _fit(classification, weights, ram_bytes, working_set_bytes),
        "license": meta.license,
        "gated": meta.gated,
        "command": command_text(hf_command_line(meta.repo, sha, include, exclude, models_dir / folder_name)),
    }


def physical_ram() -> int | None:
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return None


def _memory(args: argparse.Namespace) -> tuple[int | None, int | None]:
    """(RAM, GPU working set) for the fit label: the app's figures, else this Mac's RAM and 0.74 × RAM."""
    for option, value in (("--ram-bytes", args.ram_bytes), ("--working-set-bytes", args.working_set_bytes)):
        if value is not None and value <= 0:
            raise HubError(BAD_REQUEST, f"{option} must be a positive number of bytes.")
    ram = args.ram_bytes or physical_ram()
    working_set = args.working_set_bytes or (int(WORKING_SET_SHARE * ram) if ram else None)
    return ram, working_set


# whoami -----------------------------------------------------------------------------------------------------------


def token_source(environ=os.environ) -> str:
    """Where huggingface_hub takes the token from: "settings" for HF_TOKEN, which the app sets only from Settings
    (it strips every inherited token variable), "login" for the `hf auth login` file, else "none"."""
    if (environ.get("HF_TOKEN") or "").strip():
        return "settings"
    try:
        return "login" if get_token() else "none"
    except Exception as e:  # an OIDC exchange that fails raises (HF_OIDC_RESOURCE)
        log.warning("no token: %s", type(e).__name__)
        return "none"


# parse ------------------------------------------------------------------------------------------------------------

PASTE_HELP = "Paste a repo id like org/name, a Hugging Face link, or an hf download line."
NOT_A_DATASET = "Qwartz installs models; this is a dataset."
NOT_A_SPACE = "Qwartz installs models; this is a Space."
PASTE_LIMIT = 1 << 20  # bytes read from stdin

TOKEN_WORD = re.compile(r"hf_[A-Za-z0-9]{30,}")
TOKEN_VARIABLES = frozenset({"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGING_FACE_API"})
ASSIGNMENT = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=.*", re.DOTALL)
DOWNLOAD_PROGRAMS = frozenset({"hf", "huggingface-cli"})
# `hf download` options that take a value (huggingface_hub cli/download.py, cli/_cli_utils.py: --type is
# --repo-type's alias), and the old huggingface-cli's --local-dir-use-symlinks.
REPO_TYPE_OPTIONS = frozenset({"--repo-type", "--type"})
HONOURED_OPTIONS = frozenset({"--revision", "--include", "--exclude"})
VALUE_OPTIONS = frozenset({
    *REPO_TYPE_OPTIONS, *HONOURED_OPTIONS, "--cache-dir", "--local-dir", "--token", "--max-workers", "--format",
    "--local-dir-use-symlinks",
})  # fmt: skip
LINK_HOSTS = frozenset({"huggingface.co", "www.huggingface.co", "hf.co"})
# First path segments of huggingface.co pages that aren't models.
NOT_MODEL_PAGES = frozenset({
    "api", "blog", "chat", "collections", "docs", "enterprise", "join", "learn", "login", "models", "new",
    "new-dataset", "new-space", "organizations", "papers", "posts", "pricing", "search", "settings", "tasks",
})  # fmt: skip


@dataclass(frozen=True)
class Pasted:
    """What a pasted text asks to install. `ignored` holds the words Qwartz doesn't use, tokens shown as ***."""

    repo: str
    revision: str | None = None
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    ignored: tuple[str, ...] = ()

    def to_json(self) -> dict:
        return {
            "repo": self.repo,
            "revision": self.revision,
            "include": list(self.include),
            "exclude": list(self.exclude),
            "ignored": list(self.ignored),
        }


def parse_pasted(text: str) -> Pasted:
    """A repo id, a Hugging Face link or an `hf download` / `huggingface-cli download` line (PROTOCOL, parse).
    Raises HubError(bad_request) for anything else, or for a dataset or a Space. Never echoes the text."""
    joined = re.sub(r"\\\r?\n", " ", text).strip()  # a line continued with backslashes is one line
    if "\n" in joined:
        raise HubError(BAD_REQUEST, PASTE_HELP)
    try:
        words = shlex.split(joined)
    except ValueError:  # an unclosed quote
        raise HubError(BAD_REQUEST, PASTE_HELP) from None
    ignored: list[str] = []
    while words and (assignment := ASSIGNMENT.fullmatch(words[0])):  # leading NAME=value words
        word, name = words.pop(0), assignment.group(1)
        ignored.append(f"{name}=***" if name in TOKEN_VARIABLES else _redact(word))
    if len(words) == 1:
        return Pasted(_repo_from_word(words[0]), ignored=tuple(ignored))
    if len(words) >= 2 and os.path.basename(words[0]) in DOWNLOAD_PROGRAMS and words[1] == "download":
        return _parse_download(words[2:], ignored)
    raise HubError(BAD_REQUEST, PASTE_HELP)


def _repo_from_word(word: str) -> str:
    if TOKEN_WORD.search(word):
        raise HubError(BAD_REQUEST, PASTE_HELP)
    lowered = word.lower()
    if "://" in word or any(lowered.startswith(host + "/") for host in LINK_HOSTS):
        return _repo_from_link(word if "://" in word else "https://" + word)
    if is_repo_id(word):
        return word
    raise HubError(BAD_REQUEST, PASTE_HELP)


def _repo_from_link(url: str) -> str:
    """`https://huggingface.co/org/name/…` (or hf.co): the repo, whatever follows it."""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError:
        raise HubError(BAD_REQUEST, PASTE_HELP) from None
    if parts.scheme.lower() not in ("http", "https") or host not in LINK_HOSTS:
        raise HubError(BAD_REQUEST, PASTE_HELP)
    segments = [s for s in parts.path.split("/") if s]
    if segments and segments[0] == "datasets":
        raise HubError(BAD_REQUEST, NOT_A_DATASET)
    if segments and segments[0] == "spaces":
        raise HubError(BAD_REQUEST, NOT_A_SPACE)
    if len(segments) < 2 or segments[0] in NOT_MODEL_PAGES or not is_repo_id(f"{segments[0]}/{segments[1]}"):
        raise HubError(BAD_REQUEST, PASTE_HELP)
    return f"{segments[0]}/{segments[1]}"


def _parse_download(args: list[str], ignored: list[str]) -> Pasted:
    """The words after `hf download`: the repo, file names (which become include patterns), --revision,
    --include and --exclude (repeatable, `=` or a space); every other option goes to `ignored`. A value or a file
    name that starts with a dash is refused: hf takes it, but passed on to `inspect` it would read as an option."""
    repo: str | None = None
    revision: str | None = None
    include: list[str] = []
    exclude: list[str] = []
    positional_only = False
    i = 0
    while i < len(args):
        word = args[i]
        i += 1
        if positional_only or not word.startswith("-") or word == "-":
            if TOKEN_WORD.search(word):
                ignored.append(_redact(word))
            elif repo is None:
                repo = word
            elif word.startswith("-"):  # after `--`, or `-`
                raise HubError(BAD_REQUEST, "A file name can't start with a dash.")
            else:
                include.append(word)
            continue
        if word == "--":
            positional_only = True
            continue
        option, equals, value = word.partition("=")
        spelled = word
        if option in VALUE_OPTIONS and not equals:
            if i < len(args):
                value = args[i]
                spelled = f"{option} {value}"
                i += 1
            elif option in HONOURED_OPTIONS or option in REPO_TYPE_OPTIONS:
                raise HubError(BAD_REQUEST, f"{option} needs a value.")
        if option == "--token":
            ignored.append("--token=***" if equals else "--token ***" if spelled != word else "--token")
        elif option in REPO_TYPE_OPTIONS:
            _check_repo_type(option, value)
        elif option in HONOURED_OPTIONS:
            if not value:
                raise HubError(BAD_REQUEST, f"{option} needs a value.")
            if TOKEN_WORD.search(value):
                ignored.append(_redact(spelled))
            elif value.startswith("-"):
                raise HubError(BAD_REQUEST, f"The {option} value can't start with a dash.")
            elif option == "--revision":
                revision = value
            else:
                (include if option == "--include" else exclude).append(value)
        else:
            ignored.append(_redact(spelled))
    if repo is None:
        raise HubError(BAD_REQUEST, "The hf download line doesn't name a repo.")
    if not is_repo_id(repo):
        raise HubError(BAD_REQUEST, "The hf download line's repo isn't a repo id like org/name.")
    return Pasted(repo, revision, tuple(include), tuple(exclude), tuple(ignored))


def _check_repo_type(option: str, value: str) -> None:
    kind = value.strip().lower()
    if kind in ("dataset", "datasets"):
        raise HubError(BAD_REQUEST, NOT_A_DATASET)
    if kind in ("space", "spaces"):
        raise HubError(BAD_REQUEST, NOT_A_SPACE)
    if kind not in ("model", "models"):
        raise HubError(BAD_REQUEST, f"{option} must be model: Qwartz installs models.")


def _redact(text: str) -> str:
    return TOKEN_WORD.sub("***", text)


def _read_stdin(stream: IO | None) -> str:
    if stream is None:
        return ""
    buffer = getattr(stream, "buffer", None)
    if buffer is not None:
        return buffer.read(PASTE_LIMIT).decode("utf-8", errors="replace")
    return stream.read(PASTE_LIMIT)


# The command line -------------------------------------------------------------------------------------------------


class Emitter:
    """Writes one JSON event per line and flushes it. Stops writing once the reader has gone."""

    def __init__(self, stream: IO[str]):
        self._stream = stream
        self.broken = False

    def __call__(self, event: str, **fields) -> None:
        if self.broken:
            return
        try:
            self._stream.write(json.dumps({"event": event, **fields}, ensure_ascii=False) + "\n")
            self._stream.flush()
        except (BrokenPipeError, OSError, ValueError):
            self.broken = True
            log.warning("stdout closed; dropping further events")


Emit = Callable[..., None]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qwartz.hub",
        description="Qwartz hub helper: lists the models folder, and searches, inspects, names and installs "
        "Hugging Face models. One JSON event per stdout line.",
        allow_abbrev=False,
    )
    parser.add_argument("--fake", type=Path, metavar="FIXTURES_DIR", help="answer from recorded JSON (tests)")
    parser.add_argument("--log-level", default=os.environ.get("QWARTZ_LOG_LEVEL", "INFO"))
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    def models_dir_option(command: argparse.ArgumentParser) -> None:
        command.add_argument("--models-dir", type=Path, default=None, help="default: the workers' models folder")

    def memory_options(command: argparse.ArgumentParser) -> None:
        command.add_argument("--ram-bytes", type=int, default=None, help="this Mac's RAM, for the fit label")
        command.add_argument("--working-set-bytes", type=int, default=None, help="the GPU working set (fit label)")

    scan_command = commands.add_parser("scan", help="the models folder and paused installs", allow_abbrev=False)
    models_dir_option(scan_command)

    search = commands.add_parser("search", help="search Hugging Face for MLX models", allow_abbrev=False)
    search.add_argument("--query", required=True)
    search.add_argument("--kind", choices=tuple(KINDS_SHOWN), default="any")
    search.add_argument("--sort", choices=tuple(HUB_SORT), default="downloads")
    search.add_argument("--limit", type=int, default=30, help="1 to 100")
    memory_options(search)

    inspect = commands.add_parser("inspect", help="a repo's files, size, fit and install command", allow_abbrev=False)
    inspect.add_argument("--repo", required=True)
    inspect.add_argument("--revision", default="main")
    inspect.add_argument("--include", action="append", default=[], metavar="PATTERN")
    inspect.add_argument("--exclude", action="append", default=[], metavar="PATTERN")
    models_dir_option(inspect)
    memory_options(inspect)

    install = commands.add_parser(
        "install", help="download a repo into the models folder with hf download", allow_abbrev=False
    )
    install.add_argument("--repo", required=True)
    install.add_argument("--revision", required=True, help="the full commit sha that inspect gives")
    install.add_argument("--models-dir", type=Path, required=True)
    install.add_argument("--name", default=None, help="the folder's name (default: the repo's name)")
    install.add_argument("--include", action="append", default=[], metavar="PATTERN")
    install.add_argument("--exclude", action="append", default=[], metavar="PATTERN")

    commands.add_parser("whoami", help="the Hugging Face account in use", allow_abbrev=False)
    commands.add_parser("parse", help="read a pasted repo id, link or hf download line from stdin", allow_abbrev=False)
    return parser


def _models_dir(args: argparse.Namespace) -> Path:
    return (args.models_dir or registry.default_models_dir()).expanduser().absolute()


def _backend(args: argparse.Namespace) -> HubBackend:
    return FixtureBackend(args.fake) if args.fake is not None else HttpBackend()


def _run_scan(args: argparse.Namespace, emit: Emit) -> None:
    emit("scan", **scan(_models_dir(args)))


def _run_search(args: argparse.Namespace, emit: Emit) -> None:
    if not 1 <= args.limit <= 100:
        raise HubError(BAD_REQUEST, "--limit must be between 1 and 100.")
    ram, working_set = _memory(args)
    shown = KINDS_SHOWN[args.kind]
    count = 0
    for item in _backend(args).list_models(args.query, args.sort, args.limit):
        result = search_result(item, ram, working_set)
        if result is None or (shown is not None and result["classification"]["kind"] not in shown):
            continue
        emit("result", **result)
        count += 1
    emit("done", count=count)


def _run_inspect(args: argparse.Namespace, emit: Emit) -> None:
    ram, working_set = _memory(args)
    inspection = inspect_repo(
        _backend(args), args.repo, args.revision, args.include, args.exclude, _models_dir(args), ram, working_set
    )
    emit("inspection", **inspection)


def _run_install(args: argparse.Namespace, emit: Emit) -> int:
    from qwartz.hub_install import install  # it imports this module

    return install(
        _backend(args), args.repo, args.revision, _models_dir(args), name=args.name, include=args.include,
        exclude=args.exclude, emit=emit, stdin=sys.stdin,
    )  # fmt: skip


def _run_whoami(args: argparse.Namespace, emit: Emit) -> None:
    source = token_source()
    user = None
    if source != "none":
        account = _backend(args).whoami()
        name = account.get("name") if account is not None else None
        user = name if isinstance(name, str) and name else None  # the account name only, never an email
    emit("whoami", user=user, source=source)


def _run_parse(args: argparse.Namespace, emit: Emit) -> None:
    emit("parsed", **parse_pasted(_read_stdin(sys.stdin)).to_json())


# Each command returns None for success, or the exit status after an event that already told the app (install).
COMMANDS: dict[str, Callable[[argparse.Namespace, Emit], int | None]] = {
    "scan": _run_scan,
    "search": _run_search,
    "inspect": _run_inspect,
    "install": _run_install,
    "whoami": _run_whoami,
    "parse": _run_parse,
}


def main(argv: Sequence[str] | None = None, out: IO[str] | None = None) -> int:
    """Run one command. Events go to `out` (default: sys.stdout). Returns the exit status."""
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as e:  # usage errors (2) and --help (0): argparse has written to stderr
        return e.code if isinstance(e.code, int) else 2
    _configure_logging(args.log_level)
    emit = Emitter(out if out is not None else sys.stdout)
    started = time.monotonic()
    try:
        code = COMMANDS[args.command](args, emit)
    except HubError as e:
        log.info("%s: %s", args.command, e.code)
        emit("error", code=e.code, message=scrub(e.message))
        return 1
    except Exception as e:
        log.error("%s failed: %s", args.command, scrub(f"{type(e).__name__}: {e}"))
        emit("error", code=INTERNAL, message=scrub(f"The hub helper failed: {type(e).__name__}: {e}"))
        return 1
    if code:
        log.info("%s ended with status %d after %.2f s", args.command, code, time.monotonic() - started)
        return code
    log.info("%s done in %.2f s", args.command, time.monotonic() - started)
    return 0


def scrub(text: str) -> str:
    """`text` with anything that looks like a token, and the HF_TOKEN in use, shown as ***."""
    token = (os.environ.get("HF_TOKEN") or "").strip()
    if len(token) >= 8:
        text = text.replace(token, "***")
    return _redact(text)


LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def _configure_logging(level: str) -> None:
    try:
        logging.basicConfig(stream=sys.stderr, level=level.upper(), format=LOG_FORMAT)
    except ValueError:
        logging.basicConfig(stream=sys.stderr, level=logging.INFO)


def run_as_program(argv: Sequence[str] | None = None) -> int:
    """`python -m qwartz.hub`: lead a process group of its own, so the app can stop the helper and any child with
    one signal (PROTOCOL, Process group), keep the real stdout for events, and run the command."""
    try:
        os.setpgid(0, 0)
    except OSError:  # already a group leader (a shell job), or a session leader
        pass
    from qwartz.__main__ import protect_stdout

    out = io.TextIOWrapper(protect_stdout(), encoding="utf-8", newline="\n", write_through=True)
    try:
        return main(sys.argv[1:] if argv is None else argv, out)
    finally:
        try:
            out.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _int_in(value: object, low: int, high: int) -> int | None:
    if isinstance(value, str) and value.isdigit():
        value = int(value)
    return value if isinstance(value, int) and not isinstance(value, bool) and low <= value <= high else None


def _read_json(path: Path) -> object:
    try:
        with open(path, "rb") as f:
            return json.load(f)
    except (OSError, ValueError, UnicodeDecodeError, RecursionError):
        return None


if __name__ == "__main__":
    # Run the `qwartz.hub` module, not this `__main__` copy, so every import of qwartz.hub sees the same classes.
    from qwartz.hub import run_as_program as _run

    sys.exit(_run())
