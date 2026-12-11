from types import SimpleNamespace

import pytest
import torch

from wm_infer.models.vap.base.sampling import _flow_schedule, _step_chunk
from wm_infer.models.vap.base.stages import ARStage


@pytest.mark.parametrize("stage,video_times,action_times", [
    (ARStage.A0, [400, 400], [376.125, 501.5]),
    (ARStage.V0, [300, 400], [0, 501.5]),
    (ARStage.A1, [0, 400], [0, 376.125]),
    (ARStage.V1, [0, 300], [0, 0]),
])
def test_each_chunk_uses_its_own_time_scale(stage, video_times, action_times):
    video = dict(train_timesteps=400, inference_steps=2, shift=3)
    action = dict(video, train_timesteps=501.5)
    config = SimpleNamespace(num_interleave_chunks=2, video_flow=video, action_flow=action)
    timesteps, deltas = _flow_schedule(video if stage.is_video else action, "cpu")
    assert deltas.tolist() == [-0.25, -0.75]
    video_t, action_t = stage.chunk_timesteps(timesteps[1:], config)
    assert video_t.tolist() == [video_times]
    assert action_t.tolist() == [action_times]


@pytest.mark.parametrize("stage,dim,offset", [(ARStage.A1, 1, 0), (ARStage.V0, 3, 1)])
def test_step_only_updates_the_active_chunk(stage, dim, offset):
    sample = torch.zeros(2, 4, 1, 5)
    chunk = stage.chunk_slice(2, offset=offset)
    velocity = torch.ones_like(sample.narrow(dim, 0, 2))
    result = _step_chunk(sample, velocity, torch.tensor(-0.5), dim=dim, chunk=chunk)
    expected = torch.zeros_like(sample)
    if stage.is_video:
        expected[:, :, :, 1:3] = -0.5
    else:
        expected[:, 2:4] = -0.5
    assert torch.equal(result, expected)
    assert sample.count_nonzero() == 0
