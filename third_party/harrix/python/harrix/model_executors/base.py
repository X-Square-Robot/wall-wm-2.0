"""The four roles a model family is built from, and what each one owns.

One inference crosses three forms. Naming them makes it possible to say where
a given piece of work belongs, instead of discovering after the fact that it
landed in whichever function happened to be nearby:

    (1) transport / environment form   payload dict, env observation
    (2) neutral form                   RobotExecutorRequest, RobotAction
    (3) family form                    packed tensors in normalized space

The roles map onto the seams between them:

    InputPreprocessor    (2) -> (3)   pack, and normalize into model space
    Engine               (3) -> (3)   the forward pass, nothing else
    OutputPostprocessor  (3) -> (2)   unnormalize, and rebuild named structure
    ModelExecutor        the sequencing of the three above

The engine is the axis that varies per execution track; preprocessing and
postprocessing vary per family but not per track. Anything appearing verbatim
in both tracks of one family is in the wrong role -- it belongs in the pre/post
pair the tracks share.

A track carries two names, on two different axes, and they are not required to
match:

    the config value    what the caller is choosing between
    the directory       whose code the track is

    family    config value          directory
    qwen2_5   vanilla / optimized   wallx / overlay
    qwen3_5   vanilla               wallx
    vga       native                native
    pi05      torch / jax           torch / jax

Qwen2.5 uses ``optimized`` for its overlay on the Wall-X model.

pi05 is the case where the two coincide: ``torch`` and ``jax`` are both the
choice and the lineage, because the framework *is* what differs.

vga has one track, so there is no choice to name and the config value falls
back to naming the lineage. It was ``torch`` until the implementation moved
under ``engines/native/``; that named a framework both qwen tracks also use,
so it distinguished nothing.

What must hold in every family: ``Engine.implementation`` equals the config
value the factory dispatches on. That is what keeps ``metadata["engine"]`` --
which serving reports and evaluation logs -- naming the track a reader can
actually select.

Numeric-space conversion belongs to the pre/post pair, not to the engine: an
engine that unnormalizes makes its output mean something different from the
other track's, and the parity test that keeps the tracks honest then compares
two different quantities.

These four are base classes, not protocols. Structural typing would describe
the shape without securing it: nothing checked that a family satisfied
``ModelExecutor``, so a family could drop ``reset`` and every test would still
pass. Inheritance makes Python refuse to instantiate the family instead.

It also lets the shape carry its own invariants. ``ModelExecutor.infer`` is
concrete here precisely because it is the single-request spelling of
``infer_batch`` -- written once, it cannot drift from it, which is a stronger
guarantee than the test that used to assert each family spelled it the same
way.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from harrix.common.robot import RobotAction, RobotExecutorRequest


class InputPreprocessor(ABC):
    """(2) -> (3): one neutral request batch becomes one family tensor batch.

    Owns normalization into model space, and any optional context the request
    carries (an RTC action prefix, and later an observation history). A family
    declares which of those it supports; receiving one it did not declare is an
    error rather than a silently dropped field.

    The return type is family-private -- the engine of that family is its only
    consumer -- so it is left open here and narrowed in ``<family>/contract.py``.
    """

    @abstractmethod
    def prepare_batch(
        self, requests: Sequence["RobotExecutorRequest"]
    ) -> Any: ...


class Engine(ABC):
    """(3): normalized space in, normalized space out. One execution track.

    Loads weights, runs the forward pass, owns device-side state (KV cache,
    CUDA graphs). It does not pack inputs, does not normalize, and does not
    look back at the neutral form -- everything it needs is already in
    ``prepared``.
    """

    config: Any
    implementation: str

    @abstractmethod
    def infer_batch(self, prepared: Any) -> Any: ...

    @abstractmethod
    def reset(self) -> None: ...

    def reset_session(self, session: Any) -> None:
        """Release state owned by one episode. Default: none to release.

        Mirrors ``ModelExecutor.reset_session`` -- most tracks are stateless
        per call and never override it. A track that retains per-episode
        state (a KV window, a history buffer) overrides this to release
        exactly that, not its loaded weights or any shape-keyed compilation
        cache.
        """

    @property
    @abstractmethod
    def metadata(self) -> dict[str, Any]: ...


class OutputPostprocessor(ABC):
    """(3) -> (2): unnormalize, then rebuild the named action structure.

    The mirror of ``InputPreprocessor``: it varies per family, not per track,
    and it is where the flat ``[T, D]`` model output is split by the training
    ``dof_config`` back into named fields.
    """

    @abstractmethod
    def decode_batch(self, outputs: Any, contexts: Any) -> list["RobotAction"]: ...


class ModelExecutor(ABC):
    """Family model execution capability consumed by serving policies.

    Sequences preprocess -> engine -> postprocess. This is the axis-invariant
    part: swapping the execution track swaps the engine and nothing else.

    Subclassing is the point: every family reaches serving and evaluation
    through this one entry, and inheriting is what makes that enforceable
    rather than merely true today.
    """

    def infer(self, request: "RobotExecutorRequest") -> "RobotAction":
        """The single-request spelling of ``infer_batch``.

        Concrete, and deliberately not overridable in practice: each family
        used to write this same line, which is how the two spellings could
        drift apart. A separate ``ServingExecutor`` protocol once carried
        ``infer`` alone, on the theory that only serving needs single-request
        execution -- but every executor has it, so the split named a
        distinction that did not exist.
        """

        return self.infer_batch([request])[0]

    @abstractmethod
    def infer_batch(
        self, requests: Sequence["RobotExecutorRequest"]
    ) -> list["RobotAction"]: ...

    @abstractmethod
    def reset(self) -> None: ...

    def reset_session(self, session: Any) -> None:
        """Release state owned by one episode. Default: none to release."""

    @property
    @abstractmethod
    def metadata(self) -> dict[str, Any]: ...


class ComposedExecutor(ModelExecutor):
    """The prepare -> engine -> decode sequencing, for families shaped that way.

    Used by qwen2_5 and qwen3_5. Families that genuinely sequence differently
    -- pi05 stops before postprocessing so RLT can read the normalized form,
    vga carries a decoded video alongside the actions -- subclass
    ``ModelExecutor`` directly and write their own ``infer_batch``.

    That is the whole extension mechanism: no hooks, no overridable steps
    inside this class. Sharing the entry point is what matters; sharing the
    body only helps the families whose body is actually the same.
    """

    def __init__(self, *, family: str, preprocessor, engine, postprocessor):
        self.family = family
        self.preprocessor = preprocessor
        self.engine = engine
        self.postprocessor = postprocessor

    def infer_batch(self, requests):
        if not requests:
            return []
        prepared = self.preprocessor.prepare_batch(list(requests))
        model_outputs = self.engine.infer_batch(prepared)
        return self.postprocessor.decode_batch(
            model_outputs,
            prepared.action_contexts,
        )

    def reset(self):
        self.engine.reset()

    def reset_session(self, session):
        self.engine.reset_session(session)

    @property
    def config(self):
        return self.engine.config

    @property
    def metadata(self):
        return {
            **self.engine.metadata,
            "model_family": self.family,
        }


__all__ = [
    "ComposedExecutor",
    "Engine",
    "InputPreprocessor",
    "ModelExecutor",
    "OutputPostprocessor",
]
