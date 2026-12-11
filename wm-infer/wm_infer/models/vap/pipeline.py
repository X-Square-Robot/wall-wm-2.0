"""Public action inference from aligned camera images and measured poses."""
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from threading import RLock

import numpy as np

from .loading import load_runtime
from .processing import absolute20_to_relative20, relative20_to_absolute20


@dataclass
class _Window:
    index: int
    instruction: str
    views: np.ndarray
    state: np.ndarray
    text: object
    result: dict


@dataclass(eq=False)
class Session:
    owner: object
    episode_id: str
    actor_id: str
    previous: _Window | None = None


def _owned(result):
    return {key: value.copy() for key, value in result.items()}


def _seed(base_seed, actor, episode, window):
    digest = sha256(f"{base_seed}:{actor}:{episode}:{window}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


class Pipeline:
    def __init__(self, config):
        self.config = config
        self._lock = RLock()
        self._owner = object()
        self._text = OrderedDict()
        self.runtime = load_runtime(config)
        from .acceleration.decode_graph import enable_inference_graph
        from .acceleration.options import InferenceOptions

        self.accelerator = enable_inference_graph(self.runtime, config.engine, options=InferenceOptions())

    def new_session(self, episode_id="default", actor_id="anonymous"):
        with self._lock:
            if self.runtime is None:
                raise RuntimeError("pipeline is closed")
            if not isinstance(episode_id, str) or not episode_id.strip():
                raise ValueError("episode_id must be a nonempty string")
            return Session(self._owner, episode_id, str(actor_id))

    def reset(self, session):
        with self._lock:
            self._check_session(session)
            session.previous = None

    def _check_session(self, session):
        if not isinstance(session, Session) or session.owner is not self._owner:
            raise ValueError("session belongs to a different pipeline")

    def _text_context(self, instruction):
        if instruction not in self._text:
            context = self.runtime.encode_text(instruction)
            self._text[instruction] = context
            if len(self._text) > 8:
                self._text.popitem(last=False)
        self._text.move_to_end(instruction)
        return self._text[instruction]

    def predict(self, request, *, session=None):
        with self._lock:
            if self.runtime is None:
                raise RuntimeError("pipeline is closed")
            return self._predict(request, session)

    def _predict(self, req, session):
        rt = self.runtime
        instruction = req.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be a nonempty string")
        instruction = instruction.strip()
        window = req.get("window_index", 0)
        if type(window) is not int or window < 0:
            raise ValueError("window_index must be a nonnegative integer")
        ar = self.config.mode == "ar"
        if ar and session is None:
            raise ValueError("AR requests require a session")
        if session is not None:
            self._check_session(session)
        previous = session.previous if ar else None
        if previous is not None and previous.instruction != instruction:
            raise ValueError("reset the session before changing the instruction")
        if previous is not None and "window_index" not in req:
            raise ValueError("window_index is required after the first AR window")
        if previous is not None and previous.index == window:
            return _owned(previous.result)
        expected = 0 if previous is None else previous.index + 1
        if window != expected:
            raise ValueError(f"expected window_index={expected}, received {window}")

        views = np.asarray(req["views"])
        state = np.asarray(req["state"], dtype=np.float32)
        shape = (3, rt.cfg.model.height, rt.cfg.model.width, 3)
        if views.dtype != np.uint8 or views.shape != shape or state.shape != (20,) or not np.isfinite(state).all():
            raise ValueError(f"expected views {shape} and a finite 20-D state")
        actor = session.actor_id if session else "anonymous"
        episode = session.episode_id if ar else instruction
        seed = req.get("seed", _seed(self.config.seed, actor, episode, window))
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        text = previous.text if previous else self._text_context(instruction)
        if previous is None:
            raw = rt.sample_first_action(views[:, None], text_context=text, seed=seed)
        else:
            frames = np.asarray(req["history_views"])
            measured = np.asarray(req["history_states"], dtype=np.float32)
            if frames.dtype != np.uint8 or frames.shape != (3, rt.video_frames_per_chunk, *shape[1:]) or not np.array_equal(frames[:, -1], views):
                raise ValueError("history_views must contain 16 observations ending at views")
            if measured.shape != (rt.action_steps_per_chunk, 20) or not np.allclose(measured[-1], state, atol=1e-6, rtol=0):
                raise ValueError("history_states must contain 32 measured poses ending at state")
            relative = absolute20_to_relative20(previous.state, measured)
            prefix = rt.normalize_action_prefix(relative)
            video = np.concatenate((previous.views[:, None], frames), axis=1)
            raw = rt.sample_next_action(video, prefix, text_context=text, seed=seed)
        _, local = rt.prepare_action_for_execution(raw)
        result = dict(normalized_action=np.asarray(raw, dtype=np.float32),
                      local_action=local, action=relative20_to_absolute20(state, local))
        if ar:
            session.previous = _Window(window, instruction, views.copy(), state.copy(), text, _owned(result))
        return result

    def close(self):
        with self._lock:
            if self.accelerator is not None:
                self.accelerator.disable()
                self.accelerator = None
            self.runtime = None
            self._text.clear()
            self._owner = object()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
