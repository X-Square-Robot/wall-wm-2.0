"""Shared RoboTwin import-context setup.

Both the in-process driver and ``harrix.e2e_infer.envs.robotwin`` must put the RoboTwin
checkout on ``sys.path`` (and, for vanilla asset lookup, ``chdir`` into it)
before importing the RoboTwin ``envs`` package. This helper lives in
``harrix.utils`` (which has no heavy imports and no registration side effects)
so it can be imported from either side without triggering CUDA init or env
registration.
"""

from __future__ import annotations

import os
import sys


def prepare_robotwin_import_context(robotwin_path: str) -> None:
    """Put the RoboTwin checkout on ``sys.path`` and chdir for asset lookup.

    Inserts ``<robotwin_path>``, ``<robotwin_path>/policy`` and
    ``<robotwin_path>/description/utils`` onto ``sys.path`` so the vanilla
    ``envs`` package and the episode-instruction generator import. If the current working directory has
    no ``assets/objects/objaverse/list.json`` but the RoboTwin tree does, chdir
    into the tree so RoboTwin's relative asset paths resolve.
    """
    robotwin_path = os.path.abspath(robotwin_path)
    # description/utils holds generate_episode_instructions, which produces the
    # per-episode natural-language instruction the policy is conditioned on.
    # Without it on sys.path the import fails and every episode falls back to the
    # bare task name, changing what is being evaluated.
    for relative in ("policy", os.path.join("description", "utils")):
        candidate = os.path.join(robotwin_path, relative)
        if os.path.isdir(candidate) and candidate not in sys.path:
            sys.path.insert(0, candidate)
    if robotwin_path not in sys.path:
        sys.path.insert(0, robotwin_path)

    cwd_assets = os.path.join(
        os.getcwd(), "assets", "objects", "objaverse", "list.json"
    )
    robotwin_assets = os.path.join(
        robotwin_path, "assets", "objects", "objaverse", "list.json"
    )
    if not os.path.exists(cwd_assets) and os.path.exists(robotwin_assets):
        os.chdir(robotwin_path)
