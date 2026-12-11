from types import SimpleNamespace

import torch
import torch.nn as nn

from wall_x.model.vap.runtime.layout import VideoOnlyParallelTeacherForcingLayout
from wall_x.model.vap.runtime.sampling import shifted_sigma_schedule
from wall_x.model.vap.runtime.training import VAPTrainingModel


class _ZeroVelocityCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.action_input_dim = 2
        self.calls = []
        self.input_calls = []
        self.layout_calls = []

    def patchify(self, latents):
        return latents

    def unpatchify(self, tokens, grid):
        frames, height, width = grid
        return tokens.transpose(1, 2).reshape(
            tokens.shape[0], tokens.shape[2], frames, height, width
        )

    def forward(
        self,
        video_tokens,
        actions,
        *,
        video_timestep,
        action_timestep,
        **kwargs,
    ):
        self.layout_calls.append(kwargs.get("layout"))
        self.calls.append((video_timestep.clone(), action_timestep.clone()))
        self.input_calls.append((video_tokens.clone(), actions.clone()))
        return SimpleNamespace(
            video_velocity=torch.zeros_like(video_tokens),
            action_velocity=torch.zeros_like(actions),
        )


class _CachedZeroVelocityCore(_ZeroVelocityCore):
    def __init__(self):
        super().__init__()
        self.active_cache_calls = []
        self.prefix_only_calls = []

    def forward(self, *args, capture_action_prefix_rank=None, **kwargs):
        output = super().forward(*args, **kwargs)
        if capture_action_prefix_rank is None:
            return output
        return output, object()

    def forward_action_stage_with_prefix_cache(
        self,
        video_tokens,
        actions,
        *,
        active_action_chunk,
        **kwargs,
    ):
        self.prefix_only_calls.append(
            (
                video_tokens.clone(),
                actions.clone(),
                int(active_action_chunk),
                kwargs,
            )
        )
        start = int(active_action_chunk) * 40
        return torch.zeros_like(actions[:, start : start + 40]), object()

    def forward_active_action_with_prefix_cache(
        self,
        active_actions,
        *,
        action_timestep,
        prefix_cache,
    ):
        self.active_cache_calls.append(
            (
                active_actions.clone(),
                action_timestep.clone(),
                prefix_cache,
            )
        )
        return torch.zeros_like(active_actions)


def _config():
    return SimpleNamespace(
        num_interleave_chunks=2,
        video_frames_per_chunk=20,
        vae_temporal_stride=4,
        action_steps_per_chunk=40,
        video_flow={"shift": 1.0, "train_timesteps": 1000, "inference_steps": 2},
        action_flow={"shift": 1.0, "train_timesteps": 1000, "inference_steps": 2},
    )


def test_shifted_schedule_descends_from_noise_to_clean():
    schedule = shifted_sigma_schedule(4, shift=5.0, device=torch.device("cpu"))
    assert schedule[0].item() == 1.0
    assert schedule[-1].item() == 0.0
    assert torch.all(schedule[:-1] > schedule[1:])


def test_sequential_sampler_freezes_prefix_and_visits_four_stages():
    core = _ZeroVelocityCore()
    model = VAPTrainingModel(
        vae=nn.Identity(), core=core, config=_config(), prompter=None
    )
    condition = torch.ones(1, 1, 2, 1, 1, 1)
    video_noise = torch.full((1, 1, 2, 10, 1, 1), 3.0)
    action_noise = torch.full((1, 80, 2), 4.0)
    sample = model.sample_latents_sequential(
        condition_video_latents=condition,
        view_ids=torch.zeros(1, 1, dtype=torch.long),
        text_context=torch.zeros(1, 3, 2),
        video_noise=video_noise,
        action_noise=action_noise,
    )

    assert len(core.calls) == 8
    assert torch.equal(sample.video_latents[:, :, :, :1], condition)
    assert torch.equal(sample.video_latents[:, :, :, 1:], video_noise)
    assert torch.equal(sample.actions, action_noise)
    assert sample.stage_order == ("A0", "V0", "A1", "V1")

    # At the first step of A1, A0 and V0 are frozen at timestep zero while
    # A1 is active and V1 remains at base-noise timestep.
    video_time, action_time = core.calls[4]
    condition_tokens = 1
    video_tokens_per_chunk = 5
    assert video_time[:, :condition_tokens].unique().tolist() == [0.0]
    first_video_chunk = video_time[
        :, condition_tokens : condition_tokens + video_tokens_per_chunk
    ]
    second_video_chunk = video_time[
        :, condition_tokens + video_tokens_per_chunk :
    ]
    assert first_video_chunk.unique().tolist() == [0.0]
    assert second_video_chunk.unique().tolist() == [1000.0]
    assert action_time[:, :40].unique().tolist() == [0.0]
    assert action_time[:, 40:].unique().tolist() == [1000.0]


def test_video_from_action_reveals_a1_only_after_v0():
    core = _ZeroVelocityCore()
    model = VAPTrainingModel(
        vae=nn.Identity(), core=core, config=_config(), prompter=None
    )
    condition = torch.ones(1, 1, 2, 1, 1, 1)
    clean_actions = torch.cat(
        (torch.full((1, 40, 2), 10.0), torch.full((1, 40, 2), 20.0)),
        dim=1,
    )
    sample = model.sample_video_given_actions(
        condition_video_latents=condition,
        clean_actions=clean_actions,
        view_ids=torch.zeros(1, 1, dtype=torch.long),
        text_context=torch.zeros(1, 3, 2),
        video_noise=torch.full((1, 1, 2, 10, 1, 1), 3.0),
        action_noise=torch.full((1, 80, 2), 4.0),
    )

    assert len(core.input_calls) == 4
    for _, action_input in core.input_calls[:2]:
        assert action_input[:, :40].unique().tolist() == [10.0]
        assert action_input[:, 40:].unique().tolist() == [4.0]
    for _, action_input in core.input_calls[2:]:
        assert action_input[:, :40].unique().tolist() == [10.0]
        assert action_input[:, 40:].unique().tolist() == [20.0]
    assert torch.equal(sample.condition_actions, clean_actions)
    assert sample.stage_order == ("V0", "V1")


def test_video_only_sampler_uses_training_ptf_layout_and_ignores_actions():
    core = _ZeroVelocityCore()
    config = _config()
    config.training_mode = "video_only"
    model = VAPTrainingModel(
        vae=nn.Identity(), core=core, config=config, prompter=None
    )
    condition = torch.ones(1, 1, 2, 1, 1, 1)
    video_noise = torch.full((1, 1, 2, 10, 1, 1), 3.0)

    sample = model.sample_video_only_window(
        condition_video_latents=condition,
        view_ids=torch.zeros(1, 1, dtype=torch.long),
        text_context=torch.zeros(1, 3, 2),
        video_noise=video_noise,
    )

    assert len(core.input_calls) == 4
    assert all(
        isinstance(layout, VideoOnlyParallelTeacherForcingLayout)
        for layout in core.layout_calls
    )
    for video_input, action_input in core.input_calls:
        assert video_input.shape == (1, 16, 2)
        assert action_input.shape == (1, 160, 2)
        assert action_input.count_nonzero().item() == 0
    assert torch.equal(sample.video_latents[:, :, :, :1], condition)
    assert torch.equal(sample.video_latents[:, :, :, 1:], video_noise)
    assert sample.stage_order == ("V0", "V1")

    # First two evaluations denoise V0; last two denoise V1. Only the active
    # noisy branch receives a non-zero flow timestep.
    first_video_timestep, _ = core.calls[0]
    second_stage_timestep, _ = core.calls[2]
    assert first_video_timestep[:, 6:11].unique().tolist() == [1000.0]
    assert first_video_timestep[:, 11:].unique().tolist() == [0.0]
    assert second_stage_timestep[:, 6:11].unique().tolist() == [0.0]
    assert second_stage_timestep[:, 11:].unique().tolist() == [1000.0]


def test_action_from_video_reveals_v0_only_after_a0_and_never_v1():
    core = _ZeroVelocityCore()
    model = VAPTrainingModel(
        vae=nn.Identity(), core=core, config=_config(), prompter=None
    )
    clean_video = torch.cat(
        (
            torch.ones(1, 1, 2, 1, 1, 1),
            torch.full((1, 1, 2, 5, 1, 1), 7.0),
            torch.full((1, 1, 2, 5, 1, 1), 9.0),
        ),
        dim=3,
    )
    sample = model.sample_actions_given_video(
        clean_video_latents=clean_video,
        view_ids=torch.zeros(1, 1, dtype=torch.long),
        text_context=torch.zeros(1, 3, 2),
        video_noise=torch.full((1, 1, 2, 10, 1, 1), 3.0),
        action_noise=torch.full((1, 80, 2), 4.0),
    )

    assert len(core.input_calls) == 4
    for video_input, _ in core.input_calls[:2]:
        assert video_input[:, 1:].unique().tolist() == [3.0]
    for video_input, _ in core.input_calls[2:]:
        assert video_input[:, 1:6].unique().tolist() == [7.0]
        assert video_input[:, 6:].unique().tolist() == [3.0]
    assert torch.equal(sample.actions, torch.full((1, 80, 2), 4.0))
    assert sample.stage_order == ("A0", "A1")


def test_first_action_rollout_chunk_sees_only_initial_observation():
    core = _ZeroVelocityCore()
    model = VAPTrainingModel(
        vae=nn.Identity(), core=core, config=_config(), prompter=None
    )
    sample = model.sample_first_action_chunk_given_video(
        condition_video_latents=torch.ones(1, 1, 2, 1, 1, 1),
        view_ids=torch.zeros(1, 1, dtype=torch.long),
        text_context=torch.zeros(1, 3, 2),
        video_noise=torch.full((1, 1, 2, 10, 1, 1), 3.0),
        action_noise=torch.full((1, 80, 2), 4.0),
    )

    assert len(core.input_calls) == 2
    for video_input, _ in core.input_calls:
        assert video_input[:, 1:].unique().tolist() == [3.0]
    assert sample.active_slot == 0
    assert torch.equal(sample.generated_chunk, torch.full((1, 40, 2), 4.0))


def test_first_action_kv_cache_uses_prefix_only_first_step():
    core = _CachedZeroVelocityCore()
    model = VAPTrainingModel(
        vae=nn.Identity(), core=core, config=_config(), prompter=None
    )
    sample = model.sample_first_action_chunk_given_video(
        condition_video_latents=torch.ones(1, 1, 2, 1, 1, 1),
        view_ids=torch.zeros(1, 1, dtype=torch.long),
        text_context=torch.zeros(1, 3, 2),
        video_noise=torch.full((1, 1, 2, 10, 1, 1), 3.0),
        action_noise=torch.full((1, 80, 2), 4.0),
        use_kv_cache=True,
    )

    # Two denoise steps: the first uses I,A0 prefix-only evaluation and the
    # second uses the active-only cache path. The original full core is unused.
    assert len(core.input_calls) == 0
    assert len(core.prefix_only_calls) == 1
    assert core.prefix_only_calls[0][2] == 0
    assert len(core.active_cache_calls) == 1
    assert core.active_cache_calls[0][0].shape == (1, 40, 2)
    assert sample.active_slot == 0
    assert torch.equal(sample.generated_chunk, torch.full((1, 40, 2), 4.0))


def test_next_action_kv_cache_preserves_local_a0_v0_rolling_prefix():
    core = _CachedZeroVelocityCore()
    model = VAPTrainingModel(
        vae=nn.Identity(), core=core, config=_config(), prompter=None
    )
    sample = model.sample_next_action_chunk_given_prefix(
        condition_video_latents=torch.ones(1, 1, 2, 1, 1, 1),
        clean_prefix_video_latents=torch.full((1, 1, 2, 5, 1, 1), 7.0),
        clean_prefix_action=torch.full((1, 40, 2), 10.0),
        view_ids=torch.zeros(1, 1, dtype=torch.long),
        text_context=torch.zeros(1, 3, 2),
        video_noise=torch.full((1, 1, 2, 10, 1, 1), 3.0),
        action_noise=torch.full((1, 80, 2), 4.0),
        use_kv_cache=True,
    )

    assert len(core.input_calls) == 0
    assert len(core.prefix_only_calls) == 1
    video_input, action_input, active_chunk, _ = core.prefix_only_calls[0]
    assert active_chunk == 1
    assert video_input[:, :1].unique().tolist() == [1.0]
    assert video_input[:, 1:6].unique().tolist() == [7.0]
    assert video_input[:, 6:].unique().tolist() == [3.0]
    assert action_input[:, :40].unique().tolist() == [10.0]
    assert action_input[:, 40:].unique().tolist() == [4.0]
    assert len(core.active_cache_calls) == 1
    assert sample.active_slot == 1
    assert torch.equal(sample.generated_chunk, torch.full((1, 40, 2), 4.0))


def test_next_action_rollout_chunk_prefills_only_local_a0_v0():
    core = _ZeroVelocityCore()
    model = VAPTrainingModel(
        vae=nn.Identity(), core=core, config=_config(), prompter=None
    )
    sample = model.sample_next_action_chunk_given_prefix(
        condition_video_latents=torch.ones(1, 1, 2, 1, 1, 1),
        clean_prefix_video_latents=torch.full((1, 1, 2, 5, 1, 1), 7.0),
        clean_prefix_action=torch.full((1, 40, 2), 10.0),
        view_ids=torch.zeros(1, 1, dtype=torch.long),
        text_context=torch.zeros(1, 3, 2),
        video_noise=torch.full((1, 1, 2, 10, 1, 1), 3.0),
        action_noise=torch.full((1, 80, 2), 4.0),
    )

    assert len(core.input_calls) == 2
    for video_input, action_input in core.input_calls:
        assert video_input[:, 1:6].unique().tolist() == [7.0]
        assert video_input[:, 6:].unique().tolist() == [3.0]
        assert action_input[:, :40].unique().tolist() == [10.0]
        assert action_input[:, 40:].unique().tolist() == [4.0]
    assert sample.active_slot == 1
    assert torch.equal(sample.generated_chunk, torch.full((1, 40, 2), 4.0))
