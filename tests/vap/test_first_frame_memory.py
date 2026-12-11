from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from wall_x.data.backends.x2robot_v2.first_frame_memory import (
    EpisodeFirstObservationProcessor,
    attach_episode_first_observation_processor,
)
from wall_x.model.vap.runtime.config import VAPModelConfig
from wall_x.model.vap.runtime.data import split_vga_batch
from wall_x.model.vap.runtime.layout import InterleaveLayout, ParallelTeacherForcingLayout
from wall_x.model.vap.runtime.memory import FirstFrameMemoryTokens
from wall_x.model.vap.runtime.model import VAPTokenModel
from wall_x.model.vap.runtime.training import (
    VAPTrainingModel,
    _prepend_first_frame_memory_prefix,
)
from wall_x.model.vap.runtime.wan_bridge import (
    EncodedFirstFrameMemory,
    EncodedVideoSequence,
    PatchedVideoSequence,
    patchify_video_sequence,
    patchify_video_sequence_with_memory,
)


def _batch() -> dict:
    obs = {
        "view1": torch.zeros(2, 1, 4, 5, 3, dtype=torch.uint8),
        "view2": torch.zeros(2, 1, 4, 5, 3, dtype=torch.uint8),
        "agent_pos": torch.zeros(2, 1, 4),
    }
    next_obs = {
        "view1": torch.zeros(2, 4, 4, 5, 3, dtype=torch.uint8),
        "view2": torch.zeros(2, 4, 4, 5, 3, dtype=torch.uint8),
    }
    action = torch.zeros(2, 4, 4)
    return {
        "obs": obs,
        "next_obs": next_obs,
        "action": action,
        "dof_mask": torch.ones_like(action),
    }


def test_config_defaults_to_strict_memory_off_and_validates_enabled_contract():
    config = VAPModelConfig()
    assert config.first_frame_memory_enabled is False
    assert config.first_frame_memory_injection_mode == "gated_cross_attention"
    assert config.first_frame_memory_grid == (4, 4)
    assert config.first_frame_memory_reader_layers == (3, 9, 15, 21, 27)
    assert config.first_frame_memory_view_keys == ()
    assert config.first_frame_memory_position_mode == "window_origin"

    with pytest.raises(ValueError, match="parallel_teacher_forcing"):
        VAPModelConfig(
            first_frame_memory_enabled=True,
            parallel_teacher_forcing=False,
        )
    with pytest.raises(ValueError, match="sorted"):
        VAPModelConfig(first_frame_memory_reader_layers=(9, 3))
    with pytest.raises(ValueError, match="position_mode"):
        VAPModelConfig(first_frame_memory_position_mode="absolute")
    with pytest.raises(ValueError, match="injection_mode"):
        VAPModelConfig(first_frame_memory_injection_mode="concat")
    with pytest.raises(ValueError, match="relative_age"):
        VAPModelConfig(
            first_frame_memory_enabled=True,
            first_frame_memory_injection_mode="prefix_self_attention",
        )
    with pytest.raises(ValueError, match="viewN"):
        VAPModelConfig(first_frame_memory_view_keys=("ego",))
    with pytest.raises(ValueError, match="sorted"):
        VAPModelConfig(first_frame_memory_view_keys=("view2", "view1"))


def test_adapter_rejects_unsupported_memory_openloop_before_training():
    from wall_x.trainer.adapters.vap_base_adapter import VAPBaseAdapter

    adapter = object.__new__(VAPBaseAdapter)
    adapter.cfg = SimpleNamespace(
        model=SimpleNamespace(
            first_frame_memory_enabled=True,
            training_mode="paired_ivava",
            validation={"action_openloop": True},
        ),
        data=SimpleNamespace(dataset_type="x2robot_v2"),
    )
    with pytest.raises(ValueError, match="action_openloop=false"):
        adapter._validate_config_contract()


def test_batch_anchor_is_required_only_when_memory_is_enabled():
    batch = _batch()
    ordinary = split_vga_batch(
        batch,
        num_chunks=2,
        video_frames_per_chunk=2,
        action_steps_per_chunk=2,
    )
    assert ordinary.episode_first_video is None

    with pytest.raises(ValueError, match="fallback is forbidden"):
        split_vga_batch(
            batch,
            num_chunks=2,
            video_frames_per_chunk=2,
            action_steps_per_chunk=2,
            require_episode_first_obs=True,
        )

    batch["episode_first_obs"] = {
        "view1": torch.full_like(batch["obs"]["view1"], 11),
        "view2": torch.full_like(batch["obs"]["view2"], 22),
    }
    batch["episode_first_local_idx"] = torch.zeros(2, dtype=torch.long)
    batch["episode_first_memory_age_steps"] = torch.tensor([0, 9])
    chunks = split_vga_batch(
        batch,
        num_chunks=2,
        video_frames_per_chunk=2,
        action_steps_per_chunk=2,
        require_episode_first_obs=True,
    )
    assert torch.equal(
        chunks.episode_first_video["view2"], batch["episode_first_obs"]["view2"]
    )
    assert chunks.metadata["episode_first_memory_age_steps"].tolist() == [0, 9]


class _FakeVision:
    def __init__(self):
        self._aug_seed = None
        self.seeds = []

    @staticmethod
    def _local_to_video_frame(episode, local_index):
        return episode.st_frame + local_index

    def process_auto(self, decoded, cam_mapping, **kwargs):
        del cam_mapping, kwargs
        self.seeds.append(self._aug_seed)
        names = list(decoded)
        return {
            "camera_raw_names": names,
            "image_observations": [[frames[0]] for frames in decoded.values()],
        }


class _FakeDecoder:
    def __init__(self):
        self.calls = []

    def decode_frames(self, path, indices):
        self.calls.append((path, tuple(indices)))
        value = 7 if path.endswith("z.mp4") else 3
        return [np.full((2, 3, 3), value, dtype=np.uint8)]


def test_dataset_processor_loads_local_zero_and_preserves_rng_for_vision():
    import random

    vision = _FakeVision()
    decoder = _FakeDecoder()
    rng = random.Random(123)
    state = rng.getstate()
    episode = SimpleNamespace(
        path="/episode",
        st_frame=17,
        cam_mapping={"z": "right", "a": "left"},
    )

    class WindowStrategy:
        def compute(self, episode, frame_idx, *, rng):
            del episode, frame_idx
            # The real vision stage consumes this draw before selecting its
            # augmentation seed.  The Anchor processor must replay it only on
            # a shadow RNG, leaving ``rng`` untouched.
            rng.random()
            return {"all_indices": np.asarray([17])}

    shadow = random.Random()
    shadow.setstate(state)
    shadow.random()
    expected_seed = shadow.getrandbits(32)
    data = {
        "_episode": episode,
        "_decoder": decoder,
        "_frame_local_idx": 9,
        "_rng": rng,
        "_is_train": True,
        "_window_strategy": WindowStrategy(),
    }
    result = EpisodeFirstObservationProcessor(vision)(data)

    assert rng.getstate() == state
    assert {indices for _, indices in decoder.calls} == {(17,)}
    # VGA view ordering is sorted by raw name: a then z.
    assert result["episode_first_obs"]["view1"][0, 0, 0, 0].item() == 3
    assert result["episode_first_obs"]["view2"][0, 0, 0, 0].item() == 7
    assert result["episode_first_local_idx"] == 0
    assert result["episode_first_frame_idx"] == 17
    assert result["episode_first_memory_age_steps"] == 9
    assert vision.seeds == [expected_seed]


def test_dataset_attachment_is_explicit_and_precedes_normal_vision():
    vision = _FakeVision()

    class Source:
        name = "visual"

        def __init__(self):
            self.values = {}

        def resolve_processor(self, name, fallback):
            return self.values.get(name, fallback)

        def set_processor(self, name, value):
            self.values[name] = value

    epilogue = SimpleNamespace(_effective_output_keys=frozenset({"obs"}))
    source = Source()
    dataset = SimpleNamespace(
        _processors={"vision": vision},
        sources=[source],
        _pipeline_order=("text", "vision", "action"),
        epilogue=epilogue,
    )
    attach_episode_first_observation_processor(dataset)
    assert dataset._pipeline_order == (
        "text",
        "episode_first_obs",
        "vision",
        "action",
    )
    assert isinstance(
        source.values["episode_first_obs"], EpisodeFirstObservationProcessor
    )
    assert "episode_first_obs" in epilogue._effective_output_keys
    assert "episode_first_memory_age_steps" in epilogue._effective_output_keys


class _CountingPatchify:
    def __init__(self):
        self.calls = 0

    def patchify(self, tensor):
        self.calls += 1
        return tensor


def test_memory_patchify_is_one_call_and_does_not_change_main_tokens():
    torch.manual_seed(3)
    main_latents = torch.randn(2, 2, 8, 3, 4, 4)
    anchor_latents = torch.randn(2, 2, 8, 1, 4, 4)
    encoded = EncodedVideoSequence(
        latents=main_latents,
        view_keys=("view1", "view2"),
        raw_frames=9,
        num_chunks=2,
        future_latent_frames_per_chunk=1,
    )
    anchor = EncodedFirstFrameMemory(
        latents=anchor_latents,
        view_keys=encoded.view_keys,
    )
    view_ids = torch.tensor([[0, 2], [0, 2]])

    baseline_dit = _CountingPatchify()
    baseline = patchify_video_sequence(
        baseline_dit, encoded, view_ids=view_ids, chunk_stride=2
    )
    memory_dit = _CountingPatchify()
    actual, bank = patchify_video_sequence_with_memory(
        memory_dit,
        encoded,
        anchor,
        view_ids=view_ids,
        memory_grid=(2, 2),
        chunk_stride=2,
    )
    assert memory_dit.calls == 1
    assert torch.equal(actual.tokens, baseline.tokens)
    assert torch.equal(actual.position_ids, baseline.position_ids)
    assert bank.tokens.shape == (2, 8, 8)
    assert bank.camera_ids.tolist()[0] == [0, 0, 0, 0, 2, 2, 2, 2]


def test_memory_patchify_native_grid_preserves_every_anchor_patch():
    main_latents = torch.zeros(1, 3, 2, 3, 8, 10)
    anchor_latents = torch.arange(3 * 2 * 8 * 10, dtype=torch.float32).reshape(
        1, 3, 2, 1, 8, 10
    )
    encoded = EncodedVideoSequence(
        latents=main_latents,
        view_keys=("view1", "view2", "view3"),
        raw_frames=9,
        num_chunks=1,
        future_latent_frames_per_chunk=2,
    )
    anchor = EncodedFirstFrameMemory(
        latents=anchor_latents,
        view_keys=encoded.view_keys,
    )
    _, bank = patchify_video_sequence_with_memory(
        _CountingPatchify(),
        encoded,
        anchor,
        view_ids=torch.tensor([[0, 1, 2]]),
        memory_grid=(8, 10),
        chunk_stride=1,
    )
    expected = anchor_latents.squeeze(3).permute(0, 1, 3, 4, 2).reshape(
        1, 240, 2
    )
    assert torch.equal(bank.tokens, expected)
    assert bank.grid == (8, 10)
    assert bank.tokens.shape == (1, 240, 2)


def test_memory_patchify_selects_only_ego_without_changing_three_view_video():
    main_latents = torch.zeros(1, 3, 2, 3, 2, 2)
    ego_anchor = torch.arange(2 * 2 * 2, dtype=torch.float32).reshape(
        1, 1, 2, 1, 2, 2
    )
    encoded = EncodedVideoSequence(
        latents=main_latents,
        view_keys=("view1", "view2", "view3"),
        raw_frames=9,
        num_chunks=2,
        future_latent_frames_per_chunk=1,
    )
    anchor = EncodedFirstFrameMemory(
        latents=ego_anchor,
        view_keys=("view1",),
    )
    main, bank = patchify_video_sequence_with_memory(
        _CountingPatchify(),
        encoded,
        anchor,
        view_ids=torch.tensor([[0, 1, 2]]),
        memory_grid=(2, 2),
        chunk_stride=32,
    )

    assert main.num_views == 3
    assert bank.num_views == 1
    assert bank.tokens.shape == (1, 4, 2)
    assert torch.equal(
        bank.tokens,
        ego_anchor.squeeze(3).permute(0, 1, 3, 4, 2).reshape(1, 4, 2),
    )
    assert bank.camera_ids.tolist() == [[0, 0, 0, 0]]


def test_memory_relative_age_pe_separates_anchor_from_window_origin():
    encoded = EncodedVideoSequence(
        latents=torch.zeros(2, 1, 2, 3, 2, 2),
        view_keys=("view1",),
        raw_frames=9,
        num_chunks=2,
        future_latent_frames_per_chunk=1,
    )
    anchor = EncodedFirstFrameMemory(
        latents=torch.zeros(2, 1, 2, 1, 2, 2),
        view_keys=encoded.view_keys,
        age_steps=torch.tensor([0, 96]),
    )
    main, bank = patchify_video_sequence_with_memory(
        _CountingPatchify(),
        encoded,
        anchor,
        view_ids=torch.zeros(2, 1, dtype=torch.long),
        memory_grid=(2, 2),
        chunk_stride=32,
        position_mode="relative_age",
    )

    assert torch.equal(main.position_ids[:, 0, :2], torch.zeros(2, 2))
    assert bank.position_ids[0, :, 0].tolist() == [0.0] * 4
    assert bank.position_ids[1, :, 0].tolist() == [-96.0] * 4
    assert torch.equal(bank.position_ids[..., 1], torch.zeros(2, 4))
    assert bank.position_ids[0, :, 2:].tolist() == [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ]


def test_memory_relative_age_pe_refuses_missing_age():
    encoded = EncodedVideoSequence(
        latents=torch.zeros(1, 1, 2, 3, 1, 1),
        view_keys=("view1",),
        raw_frames=9,
        num_chunks=2,
        future_latent_frames_per_chunk=1,
    )
    anchor = EncodedFirstFrameMemory(
        latents=torch.zeros(1, 1, 2, 1, 1, 1),
        view_keys=encoded.view_keys,
    )
    with pytest.raises(ValueError, match="requires one age_steps"):
        patchify_video_sequence_with_memory(
            _CountingPatchify(),
            encoded,
            anchor,
            view_ids=torch.zeros(1, 1, dtype=torch.long),
            memory_grid=(1, 1),
            chunk_stride=32,
            position_mode="relative_age",
        )


def test_prefix_self_attention_prepends_memory_as_read_only_condition_tokens():
    patched = PatchedVideoSequence(
        tokens=torch.arange(1 * 5 * 4, dtype=torch.float32).reshape(1, 5, 4),
        position_ids=torch.zeros(1, 5, 4),
        camera_ids=torch.tensor([[0, 0, 1, 1, 1]]),
        condition_token_mask=torch.tensor([[True, True, False, False, False]]),
        grid=(5, 1, 1),
        num_chunks=1,
        num_views=1,
        condition_token_count=2,
        video_tokens_per_chunk=3,
    )
    memory = FirstFrameMemoryTokens(
        tokens=torch.full((1, 3, 4), 99.0),
        position_ids=torch.tensor(
            [[[-96.0, 0.0, 0.0, 0.0], [-96.0, 0.0, 0.0, 1.0], [-96.0, 0.0, 1.0, 0.0]]]
        ),
        camera_ids=torch.zeros(1, 3, dtype=torch.long),
        grid=(1, 3),
        num_views=1,
    )

    prefixed = _prepend_first_frame_memory_prefix(patched, memory)

    assert prefixed.condition_token_count == 5
    assert prefixed.condition_token_mask.tolist() == [
        [True, True, True, True, True, False, False, False]
    ]
    assert torch.equal(prefixed.tokens[:, :3], memory.tokens)
    assert torch.equal(prefixed.tokens[:, 3:], patched.tokens)
    assert torch.equal(prefixed.position_ids[:, :3, 0], torch.full((1, 3), -96.0))
    assert torch.equal(prefixed.camera_ids[:, :3], memory.camera_ids)
    assert prefixed.grid == patched.grid
    assert prefixed.video_tokens_per_chunk == patched.video_tokens_per_chunk

    # The first three condition tokens are Memory.  The native IVAVA mask
    # exposes every condition key to every clean/noisy Video and Action query.
    layout = ParallelTeacherForcingLayout(
        num_chunks=1,
        condition_video_tokens=prefixed.condition_token_count,
        video_tokens_per_chunk=prefixed.video_tokens_per_chunk,
        action_tokens_per_chunk=2,
    )
    assert layout.attention_mask()[:, : memory.tokens.shape[1]].all()


class _MemoryToyCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.25))
        self.last_memory = None
        self.last_video_shape = None

    @staticmethod
    def patchify(tensor):
        return tensor

    @staticmethod
    def unpatchify(tokens, grid):
        frames, height, width = grid
        return tokens.transpose(1, 2).reshape(
            tokens.shape[0], tokens.shape[2], frames, height, width
        )

    def forward(
        self,
        video_tokens,
        noisy_actions,
        *,
        first_frame_memory=None,
        **kwargs,
    ):
        del kwargs
        self.last_memory = first_frame_memory
        self.last_video_shape = tuple(video_tokens.shape)
        return SimpleNamespace(
            video_velocity=video_tokens * self.weight,
            action_velocity=noisy_actions * self.weight,
        )


def test_parallel_teacher_forcing_expands_one_anchor_per_action_xm_candidate():
    core = _MemoryToyCore()
    config = SimpleNamespace(
        first_frame_memory_enabled=True,
        first_frame_memory_grid=(1, 1),
        first_frame_memory_position_mode="relative_age",
        num_interleave_chunks=2,
        video_frames_per_chunk=2,
        action_steps_per_chunk=2,
        vae_temporal_stride=1,
        video_flow={"shift": 1.0, "train_timesteps": 1000},
        action_flow={"shift": 1.0, "train_timesteps": 1000},
        action_loss_weight=1.0,
        video_loss_weight=1.0,
        ar_loss_scale=2.0,
        action_xm_best_of_k=2,
        action_soar_mode="off",
    )
    model = VAPTrainingModel(vae=nn.Identity(), core=core, config=config)
    encoded = EncodedVideoSequence(
        latents=torch.randn(1, 2, 2, 5, 1, 1),
        view_keys=("view1", "view2"),
        raw_frames=5,
        num_chunks=2,
        future_latent_frames_per_chunk=2,
    )
    anchor = EncodedFirstFrameMemory(
        latents=torch.randn(1, 2, 2, 1, 1, 1),
        view_keys=encoded.view_keys,
        age_steps=torch.tensor([64]),
    )
    clean_actions = torch.randn(1, 4, 2)
    outputs = model._forward_parallel_teacher_forcing(
        encoded=encoded,
        first_frame_memory=anchor,
        clean_actions=clean_actions,
        dof_mask=torch.ones_like(clean_actions, dtype=torch.bool),
        view_ids=torch.tensor([[0, 2]]),
        text_context=None,
        generator=torch.Generator().manual_seed(97),
    )

    assert core.last_memory is not None
    assert core.last_memory.tokens.shape == (2, 2, 2)
    assert core.last_memory.camera_ids.tolist() == [[0, 2], [0, 2]]
    assert core.last_memory.position_ids[..., 0].tolist() == [
        [-64.0, -64.0],
        [-64.0, -64.0],
    ]
    outputs["total_loss"].backward()
    assert core.weight.grad is not None
    assert torch.isfinite(core.weight.grad)


def test_parallel_teacher_forcing_prefix_memory_uses_native_attention_and_unpatchifies():
    core = _MemoryToyCore()
    config = SimpleNamespace(
        first_frame_memory_enabled=True,
        first_frame_memory_injection_mode="prefix_self_attention",
        first_frame_memory_grid=(1, 1),
        first_frame_memory_position_mode="relative_age",
        num_interleave_chunks=2,
        video_frames_per_chunk=2,
        action_steps_per_chunk=2,
        vae_temporal_stride=1,
        video_flow={"shift": 1.0, "train_timesteps": 1000},
        action_flow={"shift": 1.0, "train_timesteps": 1000},
        action_loss_weight=1.0,
        video_loss_weight=1.0,
        ar_loss_scale=2.0,
        action_xm_best_of_k=1,
        action_soar_mode="off",
    )
    model = VAPTrainingModel(vae=nn.Identity(), core=core, config=config)
    encoded = EncodedVideoSequence(
        latents=torch.randn(1, 1, 2, 5, 1, 1),
        view_keys=("view1",),
        raw_frames=5,
        num_chunks=2,
        future_latent_frames_per_chunk=2,
    )
    anchor = EncodedFirstFrameMemory(
        latents=torch.randn(1, 1, 2, 1, 1, 1),
        view_keys=("view1",),
        age_steps=torch.tensor([64]),
    )
    clean_actions = torch.randn(1, 4, 2)

    outputs = model._forward_parallel_teacher_forcing(
        encoded=encoded,
        first_frame_memory=anchor,
        clean_actions=clean_actions,
        dof_mask=torch.ones_like(clean_actions, dtype=torch.bool),
        view_ids=torch.tensor([[0]]),
        text_context=None,
        generator=torch.Generator().manual_seed(101),
    )

    # Prefix mode uses no external gated bank.  The one Memory token is part
    # of the packed condition-video stream instead, while loss unpatchifying
    # still targets only the original five Video tokens.
    assert core.last_memory is None
    assert core.last_video_shape is not None
    assert core.last_video_shape[1] > encoded.latents.shape[3]
    assert torch.isfinite(outputs["total_loss"])
    outputs["total_loss"].backward()
    assert torch.isfinite(core.weight.grad)


def _tiny_model(*, memory: bool) -> VAPTokenModel:
    return VAPTokenModel(
        video_dim=8,
        action_dim=6,
        action_input_dim=4,
        video_output_dim=8,
        num_layers=2,
        num_heads=1,
        head_dim=8,
        video_ffn_dim=16,
        action_ffn_dim=12,
        num_chunks=2,
        rope_axes_dim=(2, 2, 2, 2),
        frequency_dim=8,
        first_frame_memory_enabled=memory,
        first_frame_memory_reader_layers=(1,),
    ).eval()


def test_zero_gated_independent_anchor_preserves_baseline_then_changes_future():
    torch.manual_seed(41)
    baseline = _tiny_model(memory=False)
    torch.manual_seed(41)
    memory_model = _tiny_model(memory=True)
    common = {
        name: value
        for name, value in memory_model.state_dict().items()
        if name in baseline.state_dict()
    }
    assert not any("first_frame_memory" in name for name in baseline.state_dict())
    assert any("first_frame_memory" in name for name in memory_model.state_dict())
    baseline.load_state_dict(common, strict=True)

    layout = InterleaveLayout(2, 1, 2, 2)
    video = torch.randn(1, 5, 8)
    action = torch.randn(1, 4, 4)
    kwargs = {
        "video_timestep": torch.zeros(1),
        "action_timestep": torch.zeros(1),
        "video_position_ids": torch.zeros(1, 5, 4, dtype=torch.long),
        "condition_video_tokens": 1,
        "text_context": torch.randn(1, 3, 8),
        "video_camera_ids": torch.tensor([[0, 0, 0, 1, 1]]),
        "layout": layout,
    }
    bank = FirstFrameMemoryTokens(
        tokens=torch.randn(1, 2, 8),
        position_ids=torch.zeros(1, 2, 4, dtype=torch.long),
        camera_ids=torch.tensor([[0, 0]]),
        grid=(1, 2),
        num_views=1,
    )
    expected = baseline(video, action, **kwargs)
    zero_gate = memory_model(video, action, first_frame_memory=bank, **kwargs)
    assert torch.equal(zero_gate.video_velocity, expected.video_velocity)
    assert torch.equal(zero_gate.action_velocity, expected.action_velocity)

    reader = memory_model.blocks[1]
    reader.first_frame_memory_video_gate.data.fill_(1.0)
    reader.first_frame_memory_action_gate.data.fill_(1.0)
    active = memory_model(video, action, first_frame_memory=bank, **kwargs)
    assert torch.equal(active.video_hidden[:, :1], zero_gate.video_hidden[:, :1])
    assert not torch.allclose(active.video_hidden[:, 1:], zero_gate.video_hidden[:, 1:])
    assert torch.equal(active.video_hidden[:, 3:], zero_gate.video_hidden[:, 3:])
    assert not torch.allclose(active.action_hidden, zero_gate.action_hidden)


def test_anchor_bank_prefix_cache_matches_full_action_forward():
    torch.manual_seed(73)
    model = _tiny_model(memory=True)
    torch.nn.init.normal_(model.action_head.head.weight, std=0.1)
    torch.nn.init.normal_(model.action_head.head.bias, std=0.1)
    reader = model.blocks[1]
    reader.first_frame_memory_video_gate.data.fill_(0.5)
    reader.first_frame_memory_action_gate.data.fill_(0.5)

    layout = InterleaveLayout(2, 1, 2, 2)
    video = torch.randn(1, 5, 8)
    action = torch.randn(1, 4, 4)
    video_positions = torch.zeros(1, 5, 4, dtype=torch.long)
    action_positions = torch.zeros(1, 4, 4, dtype=torch.long)
    camera_ids = torch.tensor([[0, 0, 0, 1, 1]])
    text_context = torch.randn(1, 3, 8)
    bank = FirstFrameMemoryTokens(
        tokens=torch.randn(1, 4, 8),
        position_ids=torch.zeros(1, 4, 4, dtype=torch.long),
        camera_ids=torch.tensor([[0, 0, 1, 1]]),
        grid=(1, 2),
        num_views=2,
    )

    stage_inputs = (
        (
            0,
            torch.tensor([[0.0, 1000.0, 1000.0, 1000.0, 1000.0]]),
            torch.tensor([[700.0, 700.0, 1000.0, 1000.0]]),
        ),
        (
            1,
            torch.tensor([[0.0, 0.0, 0.0, 1000.0, 1000.0]]),
            torch.tensor([[0.0, 0.0, 700.0, 700.0]]),
        ),
    )
    for chunk, video_timestep, action_timestep in stage_inputs:
        rank = 2 * chunk + 1
        active_start = chunk * 2
        active_end = active_start + 2
        with torch.no_grad():
            full, _ = model(
                video,
                action,
                video_timestep=video_timestep,
                action_timestep=action_timestep,
                video_position_ids=video_positions,
                action_position_ids=action_positions,
                condition_video_tokens=1,
                video_camera_ids=camera_ids,
                text_context=text_context,
                layout=layout,
                capture_action_prefix_rank=rank,
                first_frame_memory=bank,
            )
            prefix_velocity, prefix_cache = (
                model.forward_action_stage_with_prefix_cache(
                    video,
                    action,
                    active_action_chunk=chunk,
                    video_timestep=video_timestep,
                    action_timestep=action_timestep,
                    video_position_ids=video_positions,
                    action_position_ids=action_positions,
                    condition_video_tokens=1,
                    video_camera_ids=camera_ids,
                    text_context=text_context,
                    first_frame_memory=bank,
                )
            )
            cached_velocity = model.forward_active_action_with_prefix_cache(
                action[:, active_start:active_end],
                action_timestep=action_timestep[:, active_start:active_end],
                prefix_cache=prefix_cache,
            )

        assert prefix_cache.layers[0].first_frame_memory is None
        assert prefix_cache.layers[1].first_frame_memory is not None
        expected = full.action_velocity[:, active_start:active_end]
        torch.testing.assert_close(prefix_velocity, expected, rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(cached_velocity, expected, rtol=2e-5, atol=2e-5)
