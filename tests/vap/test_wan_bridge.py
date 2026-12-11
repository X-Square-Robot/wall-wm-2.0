import torch
import torch.nn as nn

from wall_x.model.vap.runtime.data import split_vga_batch
from wall_x.model.vap.runtime.wan_bridge import (
    encode_video_sequence,
    patchify_video_sequence,
    unpatchify_video_sequence,
)


class _FakeVAE(nn.Module):
    def encode(self, videos, **kwargs):
        del kwargs
        return videos[:, :, ::4, ::2, ::2]


class _FakeDiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Conv3d(3, 8, kernel_size=(1, 2, 2), stride=(1, 2, 2))

    def patchify(self, latents):
        return self.embedding(latents)

    def unpatchify(self, tokens, grid):
        frames, height, width = grid
        return tokens.transpose(1, 2).reshape(
            tokens.shape[0], tokens.shape[2], frames, height, width
        )


def _batch():
    batch_size = 2
    frames = torch.rand(batch_size, 40, 8, 8, 3)
    actions = torch.rand(batch_size, 80, 4)
    return {
        "obs": {
            "view0": torch.rand(batch_size, 1, 8, 8, 3),
            "view1": torch.rand(batch_size, 1, 8, 8, 3),
            "agent_pos": torch.rand(batch_size, 1, 4),
        },
        "next_obs": {"view0": frames, "view1": frames.clone()},
        "action": actions,
        "dof_mask": torch.ones_like(actions),
    }


def test_one_41_frame_sequence_encodes_to_i_v0_v1():
    chunks = split_vga_batch(
        _batch(), video_frames_per_chunk=20, action_steps_per_chunk=40
    )
    encoded = encode_video_sequence(
        _FakeVAE(), chunks, device="cpu", dtype=torch.float32
    )
    assert encoded.raw_frames == 41
    assert encoded.future_latent_frames_per_chunk == 5
    assert encoded.latents.shape == (2, 2, 3, 11, 4, 4)
    assert encoded.condition_mask.shape == (2, 2, 1, 11, 1, 1)
    assert encoded.condition_mask[:, :, :, 0].all()
    assert not encoded.condition_mask[:, :, :, 1:].any()

    patched = patchify_video_sequence(
        _FakeDiT(),
        encoded,
        view_ids=torch.tensor([[0, 1], [0, 1]]),
        chunk_stride=40,
        temporal_stride=8,
    )
    assert patched.tokens.shape == (2, (2 * 1 + 2 * 2 * 5) * 2 * 2, 8)
    assert patched.position_ids.shape == (2, patched.tokens.shape[1], 4)
    assert patched.camera_ids.shape == patched.tokens.shape[:2]
    assert patched.condition_token_count == 2 * 1 * 2 * 2
    assert patched.position_ids[0, : patched.condition_token_count, 1].unique().tolist() == [0]
    v0_start = patched.condition_token_count
    v0_end = v0_start + patched.video_tokens_per_chunk
    assert patched.position_ids[0, v0_start:v0_end, 0].unique().tolist() == [0]
    assert patched.position_ids[0, v0_start:v0_end, 1].unique().tolist() == [
        8,
        16,
        24,
        32,
        40,
    ]
    assert patched.position_ids[0, v0_end:, 1].unique().tolist() == [
        8,
        16,
        24,
        32,
        40,
    ]
    assert patched.position_ids[0, v0_end:, 0].unique().tolist() == [40]
    assert patched.camera_ids[0].unique().tolist() == [0, 1]
    assert patched.condition_token_mask.sum(dim=1).tolist() == [8, 8]

    velocity = torch.zeros_like(patched.tokens)
    velocity[:, v0_start:v0_end] = 1
    velocity[:, v0_end:] = 2
    restored = unpatchify_video_sequence(_FakeDiT(), velocity, patched)
    assert restored.shape == (2, 2, 8, 11, 2, 2)
    assert not restored[:, :, :, :1].any()
    assert torch.equal(restored[:, :, :, 1:6], torch.ones_like(restored[:, :, :, 1:6]))
    assert torch.equal(restored[:, :, :, 6:], torch.full_like(restored[:, :, :, 6:], 2))


def test_boundary_tokens_receive_clean_timestep_zero():
    chunks = split_vga_batch(_batch())
    encoded = encode_video_sequence(
        _FakeVAE(), chunks, device="cpu", dtype=torch.float32
    )
    patched = patchify_video_sequence(
        _FakeDiT(),
        encoded,
        view_ids=torch.tensor([[0, 1], [0, 1]]),
        chunk_stride=40,
    )
    timestep = patched.per_token_timestep(torch.tensor([100.0, 200.0]))
    assert torch.equal(
        timestep.masked_select(patched.condition_token_mask),
        torch.zeros(16),
    )
    chunk_timestep = patched.per_token_timestep(
        torch.tensor([[0.0, 300.0], [100.0, 400.0]])
    )
    start = patched.condition_token_count
    end = start + patched.video_tokens_per_chunk
    assert chunk_timestep[0, start:end].unique().tolist() == [0.0]
    assert chunk_timestep[0, end:].unique().tolist() == [300.0]
