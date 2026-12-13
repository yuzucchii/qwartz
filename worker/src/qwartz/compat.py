"""Model folders written by newer tools than the installed mflux reads (RECON §15).

transformers 5.x writes ``rope_parameters`` (with ``rope_theta`` inside) where older configs had
``rope_scaling`` and ``rope_theta``. mflux 0.24 reads only the old keys, so a folder converted with newer
tools fails to load with ``KeyError: 'rope_scaling'``. ``prepare`` gives mflux a mirror of such a folder:
every file is a symlink to the original except the translated configs. The folder itself is never written.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

COMPAT_DIR = Path.home() / "Library" / "Caches" / "qwartz" / "compat"


def translate(config: dict[str, Any]) -> dict[str, Any] | None:
    """The config with old-style rope keys added wherever only new ones exist, or None if nothing changes.

    Applies to the config itself and to every nested dict (``text_config``, ``vision_config``…). Keys that are
    already present are never overwritten, and the new keys stay for readers that want them."""
    fixed = copy.deepcopy(config)
    return fixed if _translate_in_place(fixed) else None


def _translate_in_place(config: dict[str, Any]) -> bool:
    changed = False
    rope = config.get("rope_parameters")
    if isinstance(rope, dict) and "rope_scaling" not in config:
        config["rope_scaling"] = {key: value for key, value in rope.items() if key != "rope_theta"}
        if "rope_theta" in rope and "rope_theta" not in config:
            config["rope_theta"] = rope["rope_theta"]
        changed = True
    for value in config.values():
        if isinstance(value, dict) and _translate_in_place(value):
            changed = True
    return changed


def prepare(folder: Path, cache_root: Path | None = None) -> Path:
    """The folder mflux should load: ``folder`` itself when it needs no change, else a mirror under
    ``cache_root`` (rebuilt on every call so it follows the folder)."""
    cache_root = cache_root or COMPAT_DIR
    folder = folder.resolve()
    fixes: dict[Path, dict[str, Any]] = {}
    for config_path in _visible_files(folder):
        if config_path.name != "config.json":
            continue
        try:
            config = json.loads(config_path.read_text())
        except (OSError, ValueError):
            continue  # mflux reports an unreadable config better than a guess here would
        if isinstance(config, dict) and (fixed := translate(config)) is not None:
            fixes[config_path.relative_to(folder)] = fixed
    if not fixes:
        return folder

    digest = hashlib.sha1(str(folder).encode()).hexdigest()[:10]
    mirror = cache_root / f"{folder.name}-{digest}"
    if mirror.exists() or mirror.is_symlink():
        shutil.rmtree(mirror)  # only symlinks and translated configs live here
    for source in _visible_files(folder):
        relative = source.relative_to(folder)
        target = mirror / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if relative in fixes:
            target.write_text(json.dumps(fixes[relative], indent=2))
        else:
            target.symlink_to(source)
    log.info("using a compatibility mirror for %s: translated %s", folder, ", ".join(map(str, sorted(fixes))))
    return mirror


def _visible_files(folder: Path) -> list[Path]:
    """Every file under folder, skipping hidden files and folders (such as .cache)."""
    found: list[Path] = []
    for root, dirs, files in os.walk(folder, followlinks=True):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        found.extend(Path(root) / name for name in sorted(files) if not name.startswith("."))
    return found
