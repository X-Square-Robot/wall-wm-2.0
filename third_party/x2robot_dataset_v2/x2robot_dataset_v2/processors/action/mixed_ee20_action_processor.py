"""Explicit real-robot supervision, fixed-shape zero-masked video-only rows."""
import torch
from .base import register_action_processor
from .chunk_relative_ee20_action_processor import ChunkRelativeEE20ActionProcessor


@register_action_processor("mixed_ee20chunkrel")
class MixedEE20ActionProcessor(ChunkRelativeEE20ActionProcessor):
    def __init__(self, platform_motion_filter=None, **kwargs):
        super().__init__(**kwargs)
        self._platform_motion_gate = None
        if platform_motion_filter and platform_motion_filter.get('enabled', True):
            from x2robot_dataset_v2.common.platform_motion import PlatformMotionGate
            self._platform_motion_gate = PlatformMotionGate(platform_motion_filter)
            self._output_keys |= {'platform_motion_status'}
        if self._chunk_size is None:
            raise ValueError("mixed_ee20chunkrel requires chunk_relative_targets")
        self._output_keys |= {"action_supervised", "observation_valid_mask", "dof_mask"}

    def process(self, episode, **kwargs):
        motion_status = 'not_applicable'
        motion_gate = getattr(self, '_platform_motion_gate', None)
        supervise = episode.action_supervised
        if supervise and motion_gate is not None and episode.task_name.startswith('real_robot/'):
            anchor = int(kwargs['frame_idx'])
            end = min(anchor + self.action_horizon + 1, episode.ed_frame)
            if kwargs.get('period_ed') is not None:
                end = min(end, int(kwargs['period_ed']))
            lag = int(episode.av_sync_lag)
            motion_status = motion_gate.check(
                self._find_action_json(episode), anchor + lag, end + lag)
            supervise = motion_status in ('stationary', 'missing_assumed_fixed')
        if supervise:
            result = super().process(episode, **kwargs)
            if not result or not result["mot_action_dof_mask"].bool().any():
                raise ValueError("real-robot sample has no valid action targets")
            result["action_supervised"] = torch.tensor(True)
            result.setdefault("observation_valid_mask", torch.ones(self.action_horizon, dtype=torch.bool))
            if episode.single_event_window:
                real = torch.arange(1, self.action_horizon + 1) + int(kwargs['frame_idx']) < episode.ed_frame
                result['observation_valid_mask'] &= real
                result['action_valid_mask'] &= real
                for key in ('mot_action_dof_mask', 'dof_mask'):
                    if key in result:
                        result[key] *= real[:, None].to(result[key])
                if 'mot_proprio_chunk_start_mask' in result:
                    starts = torch.arange(0, self.action_horizon, self._chunk_size) + int(kwargs['frame_idx'])
                    result['mot_proprio_chunk_start_mask'] *= (starts < episode.ed_frame)[:, None]
            result.setdefault("dof_mask", result["mot_action_dof_mask"].clone())
            if motion_gate is not None:
                result['platform_motion_status'] = motion_status
            return result
        t, d, c = self.action_horizon, 20, self._chunk_size
        zeros = lambda *shape: torch.zeros(shape, dtype=torch.float32)
        result = dict(
            action=zeros(t, d), unnorm_action=zeros(t, d), dof_mask=zeros(t, d),
            action_valid_mask=torch.zeros(t, dtype=torch.bool),
            observation_valid_mask=torch.ones(t, dtype=torch.bool),
            action_supervised=torch.tensor(False),
            obs={"agent_pos": zeros(self.low_dim_obs_horizon, d)},
            unnorm_observation_window=zeros(t, d),
            master_follower_lag="{}",
            mot_action_dof_mask=zeros(t, d),
            mot_proprio_chunk_start=zeros(t // c, d),
            mot_proprio_chunk_start_mask=zeros(t // c, d),
        )
        result[self.target_key] = zeros(t, d)
        if episode.single_event_window:
            frame = int(kwargs['frame_idx'])
            result['observation_valid_mask'] = torch.arange(1, t + 1) + frame < episode.ed_frame
        if self.action_horizon_ar:
            result["action_ar"] = zeros(self.action_horizon_ar, d)
        n = self.history_chunks * c
        if n:
            result.update(
                mot_history_action=zeros(n, d),
                mot_history_action_valid=torch.zeros(n, dtype=torch.bool),
                mot_history_action_dof_mask=zeros(n, d),
                mot_history_action_steps=torch.arange(-n, 0),
                mot_history_chunk_bounds=torch.stack((torch.arange(-n, 0, c), torch.arange(-n+c, 1, c)), -1),
                mot_action_steps=torch.arange(t),
                mot_action_chunk_bounds=torch.stack((torch.arange(0, t, c), torch.arange(c, t+1, c)), -1),
            )
        # Same optional proprio output keys as a supervised row, all unavailable.
        result.update(proprioception=zeros(self.low_dim_obs_horizon, d),
                      unnorm_proprioception=zeros(self.low_dim_obs_horizon, d),
                      agent_pos_mask=zeros(self.low_dim_obs_horizon, d))
        if motion_gate is not None:
            result['platform_motion_status'] = motion_status
        return result
