import pytest
import torch
from safetensors.torch import save_file

from wm_infer.models.vga_35b import loading, packing
from wm_infer.models.vga_35b.model import H3Spec, LoRALinear, VGA35BModel, inject_lora, set_lora_scale

SPEC = H3Spec(layers=2, dim=64, heads=4, head_dim=16, ffn=96, text_dim=40, action_hidden=32, action_ffn=48)


def _model(seed=0):
    torch.manual_seed(seed)
    model = VGA35BModel(SPEC)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.08)
    return model


def _event(text_len, latents, h=4, w=4, steps=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    tags = torch.ones(text_len, dtype=torch.long)
    tags[2:text_len - 1] = 0
    return packing.EventInput(text=torch.randn(text_len, 40, generator=g), text_tags=tags,
                              c_latent=torch.randn(1, 24, 1, h, w, generator=g), c_t=0.999,
                              audio=torch.randn(2, 32, steps, generator=g), audio_t=0.3,
                              video=torch.randn(1, 24, latents, h, w, generator=g), video_t=0.6)


def _actions(text_lens, events=None, slots=(4, 3)):
    cu = [0]
    for n in slots:
        cu.append(cu[-1] + n)
    return packing.ActionInput(
        values=torch.randn(cu[-1], 20), t=torch.tensor([0.5, 0.2][:len(slots)]),
        embodiment=torch.tensor([1, 2][:len(slots)]),
        positions=torch.cat([packing.action_positions(lt, n) for lt, n in zip(text_lens, slots)]),
        cu_seqlens=torch.tensor(cu, dtype=torch.int32), events=events, dof_mask=torch.ones(cu[-1], 20))


def test_forward_shapes_and_unpack():
    events = [_event(6, 3), _event(5, 2, h=4, w=6, steps=3, seed=1)]
    seq = packing.pack_events(events, SPEC)
    with torch.no_grad():
        video, audio = _model().forward_video(seq)
    assert video.shape == (3 * 4 + 2 * 6, 96) and audio.shape == (2 * 5 + 2 * 3, 32)
    assert video.dtype == audio.dtype == torch.float32
    videos, audios = packing.unpack(seq, video, audio)
    assert [v.shape for v in videos] == [e.video.shape for e in events]
    assert [a.shape for a in audios] == [e.audio.shape for e in events]


def test_events_of_a_pack_do_not_interact():
    model = _model()
    first, second = _event(6, 3), _event(5, 2, seed=1)
    with torch.no_grad():
        alone = model.forward_video(packing.pack_events([first], SPEC))
        packed = model.forward_video(packing.pack_events([first, second], SPEC))
    torch.testing.assert_close(packed[0][:alone[0].shape[0]], alone[0])
    torch.testing.assert_close(packed[1][:alone[1].shape[0]], alone[1])


def test_layout_restarts_positions_and_times_per_event():
    seq = packing.pack_events([_event(6, 3), _event(5, 2, seed=1)], SPEC)
    start = int(seq.cu_seqlens[1])
    assert seq.positions[0, 0] == 0 and seq.positions[start, 0] == 0
    assert seq.t_table.shape == (SPEC.time_table_rows,)
    torch.testing.assert_close(seq.t_table[:8], torch.tensor([0.6, 0.3, 0.999, 1.0] * 2))
    assert set(seq.t_index[:start].tolist()) == {0, 1, 2} and set(seq.t_index[start:].tolist()) == {4, 5, 6}


@pytest.mark.parametrize("events", [None, [1, 0]])
def test_paired_forward_matches_cached_video_kv(events):
    model = _model()
    pack = [_event(6, 3), _event(5, 2, seed=1)]
    seq = packing.pack_events(pack, SPEC)
    lens = [6, 5] if events is None else [5, 6]
    act = _actions(lens, events)
    paired = model.forward_paired(seq, act)
    cached = model.forward_action_from_kv(model.video_kv_cache(seq), act, seq)
    assert paired.shape == (7, 20)
    assert torch.equal(paired.detach(), cached)


def test_stage_b_gradients_reach_only_the_action_expert():
    model = _model()
    seq = packing.pack_events([_event(6, 3)], SPEC)
    act = _actions([6], slots=(4,))
    model.forward_paired(seq, act).square().sum().backward()
    for name, p in model.named_parameters():
        assert (p.grad is not None) == loading.is_action(name), name


def test_self_only_action_segment_reads_no_video():
    model = _model()
    act = packing.ActionInput(values=torch.zeros(1, 20), t=torch.ones(1), embodiment=torch.tensor([1]),
                              positions=torch.zeros(1, 3), cu_seqlens=torch.tensor([0, 1], dtype=torch.int32),
                              events=[-1])
    outputs = [model.forward_paired(packing.pack_events([_event(6, n, seed=n)], SPEC), act) for n in (2, 3)]
    assert torch.equal(outputs[0], outputs[1])


def test_lora_starts_at_the_base_output_and_scales():
    model = _model()
    seq = packing.pack_events([_event(6, 3)], SPEC)
    with torch.no_grad():
        base = model.forward_video(seq)[0]
        inject_lora(model, 4, 4)
        assert sum(isinstance(m, LoRALinear) for m in model.modules()) == (SPEC.layers + SPEC.refiner_layers) * 4
        assert torch.equal(model.forward_video(seq)[0], base)
        qkv = model.stages[0].video.attn.qkv_proj
        assert {n for n, _ in qkv.named_parameters()} == {
            "weight", *(f"lora_{m}_{p}" for m in "AB" for p in "qkv")}
        qkv.lora_A_k.normal_()
        qkv.lora_B_k.normal_()
        x = torch.randn(3, SPEC.dim)
        delta = (qkv(x) - torch.nn.functional.linear(x, qkv.weight)).view(3, SPEC.heads, 3, SPEC.head_dim)
        assert delta[:, :, [0, 2]].abs().max() == 0 and delta[:, :, 1].abs().max() > 0
        set_lora_scale(model, 0.5)
        torch.testing.assert_close(qkv(x) - torch.nn.functional.linear(x, qkv.weight),
                                   0.5 * delta.reshape(3, -1))


def test_adapter_and_action_files_round_trip(tmp_path):
    source = _model()
    inject_lora(source, 4, 4)
    for p in source.parameters():
        torch.nn.init.normal_(p)
    state = {n: p.detach().clone() for n, p in source.named_parameters()}
    save_file({n: t for n, t in state.items() if ".lora_" in n}, tmp_path / "lora.safetensors")
    save_file({n: t for n, t in state.items() if loading.is_action(n)}, tmp_path / "action.safetensors")
    target = _model(seed=1).to(torch.bfloat16)
    loading.load_lora(target, tmp_path / "lora.safetensors", 0.7)
    loading.load_action_expert(target, tmp_path / "action.safetensors")
    params = dict(target.named_parameters())
    for name, value in state.items():
        if ".lora_" in name or loading.is_action(name):
            assert torch.equal(params[name], value.to(torch.bfloat16)), name
    assert {m.scale for m in target.modules() if isinstance(m, LoRALinear)} == {0.7}


def test_load_base_requires_every_base_key(tmp_path, monkeypatch):
    with torch.device("meta"):
        params = [(n, p) for n, p in VGA35BModel(H3Spec(), action_expert=True).named_parameters()
                  if not loading.is_action(n)]
    monkeypatch.setattr(loading, "base_tensors", lambda asset_dir: iter(params[1:]))
    with pytest.raises(ValueError, match="missing") as error:
        loading.load_base(tmp_path, "meta", action_expert=True, decoder=False)
    assert params[0][0] in str(error.value)


def test_silence_cache_is_read_by_length(tmp_path):
    latents = {f"silence_bf16_t{n}": torch.randn(2, 32, n).to(torch.bfloat16) for n in (22, 37)}
    save_file({**latents, "silence_fp32_t22": torch.zeros(2, 32, 22)}, tmp_path / "silence.safetensors")
    silence = loading.read_silence(tmp_path / "silence.safetensors")
    assert sorted(silence) == [22, 37] and torch.equal(silence[37], latents["silence_bf16_t37"])


def test_vae_decode_windows_give_the_event_frame_count():
    from types import SimpleNamespace

    from wm_infer.models.vga_35b.vae import H3VideoVAE

    def tile(z):
        assert z.shape[2] == 7
        return torch.zeros(1, 3, 28, z.shape[3] * 16, z.shape[4] * 16)

    for latents, frames in ((3, 9), (5, 17), (19, 64), (47, 158)):
        out = H3VideoVAE._decode_clips(SimpleNamespace(_decode_tile=tile), torch.zeros(1, 24, latents, 2, 2))
        assert out.shape == (1, 3, frames, 32, 32)


def test_frame_rules():
    legal = [f for f in range(1, 200) if (f - 1) % 17 % 4 == 0]
    assert [packing.legal_frames(f) for f in (1, 2, 13, 14, 17, 18, 19, 158)] == [1, 5, 13, 17, 17, 18, 22, 158]
    assert all(packing.legal_frames(f) == f for f in legal)
    assert [packing.latents_of(f) for f in (1, 5, 13, 17, 18, 22, 64, 158)] == [1, 2, 4, 5, 6, 7, 19, 47]
    assert packing.audio_latents_of(64) == 107
    torch.testing.assert_close(packing.action_positions(10, 3, k=2)[:, 0], torch.tensor([10 + 5 / 6, 10 + 5 / 3, 12.5]))
