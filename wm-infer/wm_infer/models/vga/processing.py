"""Prepare the three camera views and decode the entire two-arm action chunk."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .conventions import (
    compose_world_rotation,
    body_deltas_to_world,
    gripper_ratio_to_raw,
    gripper_raw_to_ratio,
    rot6d_to_matrix,
)
from .images import CAMERA_ORDER, _mosaic_frame
from .statistics import (
    ZScoreNormalizer,
    clamp_translation_reach,
    expand_translation,
    load_checkpoint_mot_stats,
    MotTargetConventions,
    unscale_translation_steps,
)


@dataclass
class Processor:
    stats: object
    action_norm: object
    state_norm: object
    gripper_range: tuple | None
    layout: str

    @classmethod
    def load(cls, checkpoint, dataset_type, layout):
        path = Path(checkpoint)
        stats = load_checkpoint_mot_stats(
            path if path.is_dir() else path.parent, dataset_type=dataset_type
        )
        if (
            stats is None
            or stats.substituted_from is not None
            or stats.chunk_size != 32
        ):
            raise ValueError(
                "expected embedded action and proprio statistics for the 32-step policy"
            )
        return cls(
            stats,
            ZScoreNormalizer(stats.action_mean, stats.action_std),
            ZScoreNormalizer(stats.proprio_mean, stats.proprio_std),
            MotTargetConventions(
                gripper_ratio_by_domain=stats.gripper_ratio_by_domain
            ).gripper_range(stats.dataset_type),
            layout,
        )

    def frame(self, views):
        if isinstance(views, dict):
            data = views
        else:
            if len(views) != 3:
                raise ValueError(
                    "expected three RGB views in face, left wrist, right wrist order"
                )
            data = dict(zip(CAMERA_ORDER, views))
        resize = (240, 320) if self.layout == "top_320x384" else None
        return _mosaic_frame(data, camera_resize_hw=resize, layout=self.layout)

    def proprio(self, obs):
        state = np.asarray(obs)
        if (
            state.shape != (20,)
            or state.dtype.kind not in "fiu"
            or not np.isfinite(state).all()
        ):
            raise ValueError("state must be a finite 20-D absolute pose")
        for start in (3, 13):
            if np.linalg.det(rot6d_to_matrix(state[start : start + 6])[0]) < 0.99:
                raise ValueError("state contains a degenerate rotation")
        physical = gripper_raw_to_ratio(
            torch.from_numpy(state.astype(np.float32, copy=True)), self.gripper_range
        )
        return state, self.state_norm.normalize_data(physical.unsqueeze(0))

    def decode(self, prediction, anchor):
        normalized = prediction.detach().float().cpu()
        if (
            normalized.shape != (1, self.stats.chunk_size, 20)
            or not torch.isfinite(normalized).all()
        ):
            raise ValueError("VGA returned an invalid action chunk")
        delta = self.action_norm.unnormalize_data(normalized)
        scale = self.stats.translation_step_scale
        scaled = scale is not None and scale.get("type", "none") != "none"
        delta, _ = expand_translation(
            delta,
            self.stats.translation_companding,
            None if scaled else self.stats.max_delta_m,
        )
        if scaled:
            delta = unscale_translation_steps(delta, scale, self.stats.chunk_size)
            if self.stats.max_delta_m is not None:
                delta, _ = clamp_translation_reach(delta, self.stats.max_delta_m)
        if not torch.isfinite(delta).all():
            raise FloatingPointError("action decoding produced nonfinite values")
        physical = gripper_ratio_to_raw(delta, self.gripper_range)[0].numpy()
        if self.stats.target_space == "absolute":
            absolute = physical
        else:
            if self.stats.frame == "body":
                # Body-frame inversion uses the model-side anchor, with normalization rounding.
                _, normalized_anchor = self.proprio(anchor)
                decoded_anchor = self.state_norm.unnormalize_data(normalized_anchor)
                model_anchor = gripper_ratio_to_raw(decoded_anchor, self.gripper_range)[
                    0
                ].numpy()
                physical = body_deltas_to_world(physical, model_anchor)
            absolute = np.array(physical, dtype=np.float64, copy=True)
            for offset in (0, 10):
                absolute[:, offset : offset + 3] = (
                    anchor[offset : offset + 3] + physical[:, offset : offset + 3]
                )
                rotation = slice(offset + 3, offset + 9)
                absolute[:, rotation] = compose_world_rotation(
                    physical[:, rotation], anchor[rotation]
                )
        return dict(
            normalized_action=normalized[0].numpy().copy(),
            local_action=delta[0].numpy().copy(),
            action=absolute.astype(np.float32, copy=True),
        )
