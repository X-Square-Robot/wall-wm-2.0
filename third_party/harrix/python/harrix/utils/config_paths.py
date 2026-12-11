"""Resolve config-declared file paths without depending on the process cwd.

A harrix evaluation opens its config-declared files at three different working
directories: the launcher's (autofill, before any driver starts), ``log_dir``
(model construction, ``drivers/inproc._model_construction_cwd``) and the
RoboTwin checkout (``utils.robotwin_paths.prepare_robotwin_import_context``
chdirs there so RoboTwin's relative asset paths resolve). A plain relative path
in a YAML therefore appears to work at start-up and fails mid-run, which is the
worst of both.

The anchors below cover where a config's companion files actually live -- next
to the config inside harrix, inside wall-x, or next to the train config that
names them -- so a config can reference a repo file by its repo-relative path
and stop naming somebody's home directory.

A launcher may copy the driver config to a temporary directory before running
it, so the config file's own directory is not usable as an anchor; the harrix
package location is.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def harrix_root() -> str:
    """The harrix checkout root, i.e. the directory holding ``scripts/``."""

    # <root>/python/harrix/utils/config_paths.py -> <root>
    return os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..")
    )


def _wallx_root() -> str | None:
    try:
        import wall_x
    except Exception:
        return None
    return os.path.abspath(os.path.join(os.path.dirname(wall_x.__file__), ".."))


def candidate_paths(raw_path: str, *, relative_to: str | None = None) -> list[str]:
    """Every place ``raw_path`` could reasonably live, in priority order."""

    candidates = [os.path.join(harrix_root(), raw_path)]
    wallx = _wallx_root()
    if wallx:
        candidates.append(os.path.join(wallx, raw_path))
    if relative_to:
        candidates.append(os.path.join(os.path.dirname(relative_to), raw_path))
    candidates.append(os.path.abspath(raw_path))
    return candidates


def resolve_config_path(
    raw_path: str,
    *,
    what: str,
    relative_to: str | None = None,
    required: bool = True,
) -> str | None:
    """Turn a config-declared path into an absolute one, or fail loudly.

    An absolute path that exists is returned untouched, so nothing about
    existing configs changes. A relative one is looked for next to the harrix
    checkout first, which is what lets a config name a file this repo ships.

    ``required=True`` raises rather than returning None: silently continuing
    without one of these files means normalizing with the wrong statistics or
    preprocessing at the wrong resolution, and producing a plausible number
    while doing it.
    """

    if not raw_path:
        return None
    if os.path.isabs(raw_path) and os.path.exists(raw_path):
        return raw_path

    candidates = candidate_paths(raw_path, relative_to=relative_to)
    for candidate in candidates:
        if os.path.exists(candidate):
            if not os.path.isabs(raw_path):
                logger.info("%s=%r resolved to %s", what, raw_path, candidate)
            return candidate

    if required:
        raise FileNotFoundError(
            f"{what}={raw_path!r} could not be resolved. Tried: {candidates}. "
            "Give an absolute path, or a path relative to the harrix checkout "
            f"({harrix_root()})."
        )
    logger.warning(
        "%s=%r could not be resolved; tried: %s", what, raw_path, candidates
    )
    return None


__all__ = ["candidate_paths", "harrix_root", "resolve_config_path"]
