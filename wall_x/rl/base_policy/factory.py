"""Factory for BasePolicyExtractor — routes to the right backend.

Concrete extractor classes (TorchPi0Extractor, JaxPi0Extractor) are imported
lazily inside each branch so importing this module does not pull in torch/JAX
model weights or heavy dependencies.  Only the requested backend's branch is
executed at runtime.
"""


def make_base_policy_extractor(cfg):
    """Build and return a BasePolicyExtractor for the configured backend.

    Args:
        cfg: top-level TrainConfig; ``cfg.model.base_policy_backend`` selects
             the backend ("torch" | "jax").

    Returns:
        BasePolicyExtractor instance (not yet moved to device — caller's job).

    Raises:
        ValueError: if ``base_policy_backend`` is not a known value.
    """
    backend = cfg.model.base_policy_backend
    if backend == "torch":
        from wall_x.rl.base_policy.torch_pi0 import TorchPi0Extractor

        return TorchPi0Extractor(cfg=cfg)
    if backend == "jax":
        try:
            from wall_x.rl.base_policy.jax_pi0 import JaxPi0Extractor
        except ModuleNotFoundError as exc:
            if exc.name == "wall_x.rl.base_policy.jax_pi0":
                raise RuntimeError(
                    "The JAX base-policy backend is not included in this "
                    "public source distribution."
                ) from exc
            raise

        return JaxPi0Extractor(cfg=cfg)
    raise ValueError(
        f"unknown base_policy_backend={backend!r} (expected 'torch'|'jax')"
    )
