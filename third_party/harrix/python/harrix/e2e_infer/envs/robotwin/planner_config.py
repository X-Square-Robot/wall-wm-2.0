"""Materialize the bundled curobo planner configs for a run.

The templates carry a ``__ROBOTWIN_PATH__`` placeholder because the RoboTwin
tree lives at a deployment-specific path. This module owns the substitution, so
the entry point ``python -m harrix.e2e_infer.drivers --config <yaml>`` resolves
``auto`` itself instead of passing it through verbatim to the planner.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

AUTO = "auto"
_PLACEHOLDER = "__ROBOTWIN_PATH__"
_TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), "curobo_yml_overrides")
_REQUIRED = ("curobo_left.yml", "curobo_right.yml")


def bundled_embodiments() -> list[str]:
    """Embodiment names this package ships planner templates for."""

    if not os.path.isdir(_TEMPLATE_DIR):
        return []
    return sorted(
        name
        for name in os.listdir(_TEMPLATE_DIR)
        if os.path.isdir(os.path.join(_TEMPLATE_DIR, name))
    )


def resolve_planner_yml_dir(
    planner_yml_dir: str | None,
    *,
    robotwin_path: str,
    embodiment: str,
    output_root: str,
) -> str | None:
    """Return the directory RoboTwin should read planner configs from.

    ``None`` keeps RoboTwin's own embodiment directory. An explicit directory is
    validated and used as-is. ``"auto"`` renders the bundled templates for
    ``embodiment`` under ``output_root``.
    """

    if not planner_yml_dir:
        return None
    if planner_yml_dir != AUTO:
        _require_planner_files(planner_yml_dir)
        return os.path.abspath(planner_yml_dir)
    return _materialize(
        robotwin_path=robotwin_path,
        embodiment=embodiment,
        output_root=output_root,
    )


def _require_planner_files(directory: str) -> None:
    missing = [
        name
        for name in _REQUIRED
        if not os.path.isfile(os.path.join(directory, name))
    ]
    if missing:
        raise FileNotFoundError(
            f"planner_yml_dir={directory!r} does not contain {missing}; expected "
            f"{list(_REQUIRED)}. Use planner_yml_dir: {AUTO!r} to render the "
            "bundled templates instead."
        )


def _materialize(*, robotwin_path: str, embodiment: str, output_root: str) -> str:
    template_dir = os.path.join(_TEMPLATE_DIR, embodiment)
    if not os.path.isdir(template_dir):
        available = bundled_embodiments()
        raise FileNotFoundError(
            f"planner_yml_dir={AUTO!r} has no bundled templates for embodiment "
            f"{embodiment!r}; bundled: {available}. Point planner_yml_dir at a "
            "directory holding this embodiment's curobo yml files instead."
        )
    if not robotwin_path:
        raise ValueError(
            f"planner_yml_dir={AUTO!r} needs env.robotwin.robotwin_path to "
            "substitute into the bundled templates"
        )

    # The last path segment must keep the embodiment name: RoboTwin selects its
    # planner branch by substring-matching the yml path
    # (envs/robot/planner.py: `if not ("aloha-agilex" in self.yml_path)`), so a
    # flat output directory silently switches to the wrong frame convention.
    out_dir = os.path.join(os.path.abspath(output_root), "curobo_yml", embodiment)
    os.makedirs(out_dir, exist_ok=True)
    rendered = []
    for name in sorted(os.listdir(template_dir)):
        if not name.endswith(".yml"):
            continue
        with open(os.path.join(template_dir, name), "r", encoding="utf-8") as handle:
            body = handle.read()
        target = os.path.join(out_dir, name)
        with open(target, "w", encoding="utf-8") as handle:
            handle.write(body.replace(_PLACEHOLDER, robotwin_path))
        rendered.append(name)

    _require_planner_files(out_dir)
    logger.info(
        "planner_yml_dir=%s -> rendered %s for embodiment %r into %s",
        AUTO,
        rendered,
        embodiment,
        out_dir,
    )
    return out_dir


__all__ = ["AUTO", "bundled_embodiments", "resolve_planner_yml_dir"]
