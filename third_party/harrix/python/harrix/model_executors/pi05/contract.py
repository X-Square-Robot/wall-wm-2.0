"""PI0.5 engine contract shared by both execution tracks.

An engine is one execution track for the family:

- ``jax``: follows the reference JAX/OpenPI model ABI, so outputs stay
  bit-identical to the reference inference script.
- ``torch``: the harrix-owned torch implementation.

pi05 was the only family with two tracks and no declared contract -- qwen2_5
and qwen3_5 both had one, and vga has one with a single track. Two tracks
answering to nothing written down is the case a contract exists for: the
executor calls four things on whichever engine it was handed, and until now
that list lived only in the executor's body.

``metadata`` must name the track under ``"engine"``. Both engines hardcoded
that as a string literal while every other family derives it from
``implementation``; deriving it means the name in the metadata and the name
the factory dispatches on cannot drift apart.

Deliberately not in this contract: ``extract_base_features``. Both engines
have a method by that name and the two signatures have nothing in common --
jax takes a list of prepared samples plus a sample seed, torch takes a single
observation. Neither is called from outside its own engine, so it is per-track
internal work that happens to carry a public name, and declaring it here would
assert a shared meaning that does not exist.

This module must stay import-free of ``engines/`` (types only, no cycles).
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from harrix.model_executors.base import Engine


class Pi05Engine(Engine):
    """Capability one execution track must provide to the family executor.

    Narrows the generic ``Engine`` role with the two extras pi05 needs: RLT
    feature extraction, which is why ``Pi05Executor`` stops before
    postprocessing rather than using ``ComposedExecutor``.

    The members stay abstract. Redeclaring one without ``@abstractmethod``
    would override the base's abstract version with a concrete method whose
    body is ``...``, so a track that forgot to implement it would instantiate
    fine and return None at inference.
    """

    config: Any
    implementation: str

    @abstractmethod
    def infer_batch(self, samples) -> Any:
        """Run one prepared batch and return actions in normalized space."""

    @abstractmethod
    def extract_rlt_features(self, samples, *, proprio_dim, device=None):
        """Return ``(z_images, reference_actions, proprio)`` for RLT.

        The one place a caller needs the (3) form rather than a decoded
        action, which is what ``Pi05Executor.run_engine_batch`` exposes.
        """

    @abstractmethod
    def reset(self) -> None: ...

    @property
    @abstractmethod
    def metadata(self) -> dict: ...


__all__ = ["Pi05Engine"]
