"""VGA model-family lifecycle."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable

from harrix.common.robot import RobotAction, RobotExecutorRequest
from harrix.model_executors.vga.contract import VGAEngineOutput
from harrix.model_executors.base import ModelExecutor


@dataclasses.dataclass(frozen=True)
class VGAExecutionResult:
    actions: list[RobotAction]
    videos: object | None = None


class VGAExecutor(ModelExecutor):
    """Prepare requests, run one backend and decode canonical robot actions."""

    def __init__(
        self,
        *,
        model_spec,
        preprocessor,
        engine,
        postprocessor,
    ):
        self.model_spec = model_spec
        self.preprocessor = preprocessor
        self.engine = engine
        self.postprocessor = postprocessor

    def infer_batch(
        self,
        requests: Iterable[RobotExecutorRequest],
    ) -> list[RobotAction]:
        """The neutral entry: actions only, so never pay to decode a video.

        This overrides the configured default rather than reading it. The
        return type is ``list[RobotAction]``, which has nowhere to put a
        video, so decoding one here would be work whose result is discarded.
        Callers that want the video call ``infer_batch_with_video``.
        """

        return self.infer_batch_with_video(requests, decode_video=False).actions

    def infer_batch_with_video(
        self,
        requests: Iterable[RobotExecutorRequest],
        *,
        decode_video: bool | None = None,
    ) -> VGAExecutionResult:
        """Run the full pipeline and return the video alongside the actions.

        ``decode_video=None`` defers to the checkpoint's ``output_video``,
        which the preprocessor holds next to the family's other defaults.
        """

        requests = list(requests)
        if not requests:
            return VGAExecutionResult([])
        prepared = self.preprocessor.prepare_batch(
            requests,
            decode_video=decode_video,
        )
        output = self.engine.infer_batch(prepared)
        if not isinstance(output, VGAEngineOutput):
            raise TypeError(
                f"VGA engine must return VGAEngineOutput; got {type(output).__name__}"
            )
        return VGAExecutionResult(
            actions=self.postprocessor.decode_batch(
                output.normalized_actions,
                prepared.action_contexts,
            ),
            videos=output.videos,
        )

    def reset(self):
        self.engine.reset()


    @property
    def metadata(self):
        return {
            **self.engine.metadata,
            "model_family": "vga",
            "action_horizon": self.model_spec.action_horizon,
            "action_dim": self.model_spec.action_dim,
            "num_frames": self.model_spec.num_frames,
            "num_views": self.model_spec.num_views,
        }


__all__ = ["VGAExecutionResult", "VGAExecutor"]
