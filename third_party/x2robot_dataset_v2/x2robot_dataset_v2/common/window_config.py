"""WindowConfig -- unified window parameters for the entire pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict


@dataclass(frozen=True)
class WindowConfig:
    """Single source of truth for all temporal window parameters.

    Parsed from the ``window:`` block in YAML and injected into processors.
    """

    # Action prediction window
    action_horizon: int = 0  # total action prediction length (= flow horizon)
    action_horizon_ar: int = 0  # AR subset (0 = no AR action output)

    # Observation window
    obs_horizon: int = 1  # proprioception history length

    # Visual frame window (fed to WindowStrategy)
    history_length: int = 0
    history_interval: int = 1
    future_length: int = 0
    future_interval: int = 1

    # Window strategy type (which WindowStrategy subclass to use)
    strategy_type: str = "fixed_window"

    # Boundary padding control
    allow_boundary_padding: bool = True  # True=pad boundary frames, False=exclude them
    left_padding: bool = True   # pad obs window when at episode start
    right_padding: bool = True  # pad action window when at episode end

    @property
    def left_margin(self) -> int:
        """Frames needed before the anchor (FixedWindow formula).

        Note: margin-based filter injection now uses
        :attr:`WindowStrategy.required_margins` so that each strategy
        can compute its own correct margin.  This property is kept for
        informational use only.
        """
        return self.history_length * self.history_interval

    @property
    def right_margin(self) -> int:
        """Frames needed after the anchor (FixedWindow formula).

        See :attr:`left_margin` note.
        """
        return max(
            self.future_length * self.future_interval,
            self.action_horizon,
        )

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "WindowConfig":
        """Parse from YAML dict.

        ``allow_boundary_padding: false`` is a convenience shorthand that
        disables both ``left_padding`` and ``right_padding``.  Explicit
        per-side flags take precedence when ``allow_boundary_padding`` is
        not set.
        """
        allow_boundary_padding = cfg.get("allow_boundary_padding", True)
        left_padding = cfg.get("left_padding", True)
        right_padding = cfg.get("right_padding", True)
        # Convenience shorthand: disables both sides
        if not allow_boundary_padding:
            left_padding = False
            right_padding = False
        return cls(
            action_horizon=cfg.get("action_horizon", 0),
            action_horizon_ar=cfg.get("action_horizon_ar", 0),
            obs_horizon=cfg.get("obs_horizon", 1),
            history_length=cfg.get("history_length", 0),
            history_interval=cfg.get("history_interval", 1),
            future_length=cfg.get("future_length", 0),
            future_interval=cfg.get("future_interval", 1),
            strategy_type=cfg.get("type", "fixed_window"),
            allow_boundary_padding=allow_boundary_padding,
            left_padding=left_padding,
            right_padding=right_padding,
        )
