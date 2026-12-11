"""What a Qwen-VLAct checkpoint is, resolved once and shared by every role.

The qwen families had no spec at all. Each role went to the raw
``train_config`` dict for what it needed, and the postprocessor did not even
do that -- it read ``predict_action_keys`` off the incoming request's
``RobotStateActionData``, so the caller decided how the model's own output
got split into named fields.

Two callers, two sources for that list:

    serving   data_config["predict_action_keys"]  (the training data config)
    eval      task.dof_config.keys()              (the task contract)

Nothing checked that they agree. They are the same list in every checkpoint
seen so far -- vga's spec has asserted ``predict_action_keys == tuple(dof_config)``
since it was written -- but "so far" is not a guarantee, and a mismatch would
silently write the predicted chunk under the wrong field names.

So this resolves the list once, from the training data config, and refuses to
build when the task contract disagrees. Picking one source without checking
would have moved the ambiguity rather than removed it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping


@dataclasses.dataclass(frozen=True)
class QwenVLActModelSpec:
    """Checkpoint facts the four roles share."""

    dof_config: Mapping[str, int]
    agent_pos_config: Mapping[str, int]
    predict_action_keys: tuple[str, ...]
    obs_action_keys: tuple[str, ...]
    action_horizon: int
    action_dim: int
    norm_key: str

    @classmethod
    def load(cls, config) -> "QwenVLActModelSpec":
        task = config.cfg.task
        dof_config = dict(task.dof_config)
        agent_pos_config = dict(task.agent_pos_config)

        data_config = getattr(config, "data_config", None)
        declared = None
        if data_config is not None:
            declared = getattr(data_config, "predict_action_keys", None)
            if declared is None and isinstance(data_config, Mapping):
                declared = data_config.get("predict_action_keys")

        from_task = tuple(dof_config)
        if declared is not None and tuple(declared) != from_task:
            raise ValueError(
                "the checkpoint's two statements of predict_action_keys "
                f"disagree: data_config says {tuple(declared)}, dof_config "
                f"says {from_task}. The decoded chunk would be written under "
                "whichever list the caller happened to supply."
            )

        return cls(
            dof_config=dof_config,
            agent_pos_config=agent_pos_config,
            predict_action_keys=from_task,
            obs_action_keys=tuple(agent_pos_config),
            action_horizon=int(config.action_horizon),
            action_dim=sum(dof_config.values()),
            norm_key=config.norm_key,
        )


__all__ = ["QwenVLActModelSpec"]
