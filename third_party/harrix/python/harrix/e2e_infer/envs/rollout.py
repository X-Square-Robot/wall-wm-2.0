"""Episode replay recording, shared by every simulator.

Neither simulator ships a recorder: robosuite exposes camera pixels and nothing
else, LIBERO's VideoWriter is a caller-side utility its envs never touch, and
RoboTwin offers two ``stdin.write`` calls that require the caller to build and
own an ffmpeg process. Recording is therefore ours, and this is where it lives.

What a simulator still owns, because it cannot be shared honestly:

- pulling one frame out of its own observation (one expression, different key
  and orientation per simulator),
- when to call ``add`` -- per physics step, per action, or per chunk,
- the episode label, since episode identity differs per simulator,
- any render-policy interaction. Enabling capture is not passive for LIBERO:
  it forces rendering the run would otherwise skip.

Frames stream to the encoder rather than accumulating in a list, so memory is
constant instead of scaling with episode length.
"""

from __future__ import annotations

import logging
import os

import numpy as np

logger = logging.getLogger(__name__)


def resolve_rollout_dir(out_dir: str | None, *, log_dir: str) -> str | None:
    """Anchor a relative rollout directory to the run's own output directory.

    RoboTwin evaluation runs with the process cwd inside the RoboTwin checkout,
    because RoboTwin resolves its asset paths relatively
    (``harrix.utils.robotwin_paths.prepare_robotwin_import_context``). That
    checkout is typically a shared, read-mostly install, so a relative
    ``rollout_dir`` -- the natural thing to write in a YAML -- would deposit MP4s
    inside someone else's simulator tree instead of alongside the run's report.
    ``log_dir`` gets the same treatment in the in-process driver for the same
    reason.
    """

    out_dir = (out_dir or "").strip()
    if not out_dir:
        return None
    if os.path.isabs(out_dir):
        return out_dir
    return os.path.join(os.path.abspath(log_dir), out_dir)


class EpisodeRecorder:
    """Write one MP4 per episode, named for its outcome.

    A recorder that breaks must not fail the evaluation it is observing, so a
    write error disables recording for the rest of the run and logs once.
    """

    def __init__(self, out_dir: str | None, *, fps: int = 30) -> None:
        self._out_dir = out_dir or None
        self._fps = int(fps)
        self._writer = None
        self._part_path: str | None = None
        self._ep_key: str | None = None
        self._frames = 0
        self._broken = False

    @property
    def enabled(self) -> bool:
        return self._out_dir is not None and not self._broken

    def begin(self, ep_key: str) -> None:
        """Open a new episode. ``ep_key`` names the file; the outcome is appended.

        A still-open episode means the previous one never reached ``end`` -- an
        episode that raised, for instance. Close it as a failure rather than
        dropping it: that recording is the one worth watching.
        """

        if self._writer is not None:
            self.end(success=False)
        if not self.enabled:
            return
        self._ep_key = ep_key
        self._frames = 0
        self._part_path = os.path.join(self._out_dir, f"{ep_key}.part.mp4")
        try:
            import imageio

            os.makedirs(self._out_dir, exist_ok=True)
            # macro_block_size=1: the default silently rescales frames whose
            # dimensions are not a multiple of 16.
            self._writer = imageio.get_writer(
                self._part_path, fps=self._fps, macro_block_size=1
            )
        except Exception as error:
            self._disable("open", error)

    def add(self, frame) -> None:
        """Append one frame. Anything not already uint8 is clipped and cast."""

        if self._writer is None or frame is None:
            return
        try:
            array = np.asarray(frame)
            if array.dtype != np.uint8:
                array = np.clip(array, 0, 255).astype(np.uint8)
            self._writer.append_data(array)
            self._frames += 1
        except Exception as error:
            self._disable("append", error)

    def end(self, success: bool) -> str | None:
        """Close the episode and name the file for its outcome."""

        writer, part_path, ep_key, frames = (
            self._writer,
            self._part_path,
            self._ep_key,
            self._frames,
        )
        self._writer = self._part_path = self._ep_key = None
        self._frames = 0
        if writer is None:
            return None
        try:
            writer.close()
        except Exception as error:
            self._disable("close", error, part_path)
            return None
        if not frames:
            _remove_quietly(part_path)
            return None

        final_path = os.path.join(
            self._out_dir, f"{ep_key}--success={int(bool(success))}.mp4"
        )
        try:
            os.replace(part_path, final_path)
        except Exception as error:
            self._disable("rename", error, part_path)
            return None
        logger.info("Saved episode replay: %s (%d frames)", final_path, frames)
        return final_path

    def _disable(self, stage: str, error: Exception, part_path: str | None = None) -> None:
        self._broken = True
        self._writer = None
        # end() clears _part_path before it can fail, so callers past that point
        # must hand the path in. Without it the orphaned .part.mp4 survived, and
        # a partial file sitting next to the finished ones reads as a complete
        # episode -- exactly the wrong impression for the run that broke.
        _remove_quietly(part_path if part_path is not None else self._part_path)
        self._part_path = None
        logger.warning(
            "episode replay disabled after a %s error; the evaluation continues: %r",
            stage,
            error,
        )


def _remove_quietly(path: str | None) -> None:
    if not path:
        return
    try:
        os.remove(path)
    except OSError:
        pass


__all__ = ["EpisodeRecorder"]
