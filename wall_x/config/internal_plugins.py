"""Internal config plugin registration.

Core config loading imports this module opportunistically, so internal builds
can keep support for private datasets, model families, and optimizer variants
without hard-coding those entries into the base config package.
"""

from __future__ import annotations


def register_internal_config_plugins() -> None:
    """Import internal modules that register typed config dataclasses."""
    from wall_x.config.model_config import QActModelConfig
    from wall_x.config.registry import register_model_config

    # Internal QAct variants reuse the base QAct dataclass, but keep their
    # variant names registered through this plugin.
    register_model_config("qwen3", "qwen3_5")(QActModelConfig)

    # Data backends and their typed config schemas.
    import wall_x.data.backends.x2robot_v1  # noqa: F401
    import wall_x.data.backends.x2robot_v1.config  # noqa: F401
    import wall_x.data.backends.x2robot_v2  # noqa: F401
    import wall_x.data.backends.x2robot_v2.config  # noqa: F401

    # Optional model families and their model-owned data contracts.
    import wall_x.model.pi0.config  # noqa: F401
    import wall_x.model.vap.config  # noqa: F401
    import wall_x.model.vga.config  # noqa: F401
    import wall_x.model.uni.config  # noqa: F401
    import wall_x.model.vga_35b.config  # noqa: F401
    import wall_x.data.backends.vga_35b.config  # noqa: F401
    import wall_x.data.backends.uni.config  # noqa: F401
    import wall_x.data.backends.synthetic_vap  # noqa: F401
    import wall_x.data.backends.synthetic_vap.config  # noqa: F401
    import wall_x.rl.config  # noqa: F401  # RLT (model_type='rlt') — RL 世界自注册

    # Legacy Wall-X Muon optimizer.
    import wall_x.trainer.optimizer.muon  # noqa: F401
    import wall_x.trainer.optimizer.muon.config  # noqa: F401


__all__ = ["register_internal_config_plugins"]
