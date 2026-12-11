"""One set of VGA weights, with independent policy state per episode."""
from dataclasses import dataclass
from threading import RLock
from weakref import WeakSet

import torch

from .loading import load_models, make_policy
from .processing import Processor
from .statistics import TARGET_SPACE_CHUNK_RELATIVE


@dataclass(eq=False)
class Session:
    policy: object
    seed: int
    generator: torch.Generator
    index: int = 0
    instruction: str | None = None
    failed: bool = False


class Pipeline:
    def __init__(self, config):
        self.config = config
        self._lock = RLock()
        self._sessions = WeakSet()
        self.models = load_models(config)
        layout = self.models.cfg.get("mot_mosaic_layout", "top_320x384")
        self.processor = Processor.load(config.weights, config.dataset_type, layout)
        model_space = self.models.cfg.get("mot_action_target_space", TARGET_SPACE_CHUNK_RELATIVE)
        if self.processor.stats.target_space != model_space:
            raise ValueError(f"model.mot_action_target_space={model_space!r} differs from "
                             f"stats.target_space={self.processor.stats.target_space!r}")

    def new_session(self, *, seed=None):
        with self._lock:
            if self.models is None:
                raise RuntimeError("pipeline is closed")
            seed = self.config.seed if seed is None else seed
            if type(seed) is not int:
                raise ValueError("seed must be an integer")
            gen = torch.Generator(device=self.models.device).manual_seed(seed)
            session = Session(make_policy(self.models, self.config), seed, gen)
            self._sessions.add(session)
            return session

    def reset(self, session):
        with self._lock:
            self._check(session)
            session.policy.reset()
            session.generator.manual_seed(session.seed)
            session.index, session.instruction, session.failed = 0, None, False

    def _check(self, session):
        if not isinstance(session, Session) or session not in self._sessions:
            raise ValueError("unknown session or closed pipeline")

    @torch.inference_mode(False)
    @torch.no_grad()
    def predict(self, request, *, session=None):
        with self._lock:
            if self.models is None:
                raise RuntimeError("pipeline is closed")
            if session is None:
                session = self.new_session(seed=request.get("seed"))
            self._check(session)
            if session.failed:
                raise ValueError("reset the session after a failed policy update")
            index = request.get("window_index", session.index)
            if type(index) is not int or index != session.index:
                raise ValueError(f"expected window_index={session.index}")
            text = request.get("instruction")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("instruction must be a nonempty string")
            if session.instruction and session.instruction != text:
                raise ValueError("reset the session before changing the task")
            anchor, proprio = self.processor.proprio(request["state"])
            pixels = self.processor.frame(request["views"]).unsqueeze(0).to(self.models.device)
            history = request.get("recent_views", ())
            cadence = self.models.cfg["mot_history_stride"]
            expected = len(range(cadence, self.config.execution_steps, cadence)) if index else 0
            if len(history) != expected:
                raise ValueError(f"expected {expected} intermediate views at stride {cadence}")
            recent = [self.processor.frame(views).unsqueeze(0).to(self.models.device) for views in history]
            try:
                result = session.policy.step(pixels, proprio.to(self.models.device), text, recent_frames=recent or None,
                                             generator=session.generator)
                output = self.processor.decode(result["action"], anchor)
            except BaseException:
                session.failed = True
                raise
            session.index += 1
            session.instruction = text
            output["replanned"] = bool(result["prefilled"])
            return output

    def close(self):
        with self._lock:
            if self.models is None:
                return
            for session in list(self._sessions):
                session.policy.reset()
                session.policy = None
            self._sessions.clear()
            for runtime in (self.models.runtime, getattr(self.models.planner, "runtime", None)):
                if runtime is not None:
                    runtime.clear()
            self.models = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
