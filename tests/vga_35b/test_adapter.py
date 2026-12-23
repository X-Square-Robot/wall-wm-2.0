"""VGA-35B training adapter on a tiny model with stand-in encoders."""
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file, save_file

from wall_x.config.loader import _build_train_config
from wall_x.model.vga_35b import batch as vbatch
from wall_x.model.vga_35b import export
from wall_x.model.vga_35b.config import VGA35BModelConfig
from wall_x.trainer.adapters import vga_35b_model_adapter
from wall_x.trainer.adapters.vga_35b_model_adapter import VGA35BAdapter
from wall_x.trainer.fsdp_trainer import checkpoint_io
from wm_infer.models.vga_35b import loading, packing
from wm_infer.models.vga_35b.model import H3Spec, VGA35BModel, inject_lora

REPO = Path(__file__).resolve().parents[2]
SPEC = H3Spec(layers=2, dim=64, heads=4, head_dim=16, ffn=96, text_dim=40, action_hidden=32, action_ffn=48)
FRAMES = (5, 9)


def _model(action_expert=True, seed=0):
    torch.manual_seed(seed)
    model = VGA35BModel(SPEC, action_expert=action_expert)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.08)
    return model.requires_grad_(False)


class _Text:
    """Deterministic stand-in for the Qwen encoder: hidden states depend on the text only."""

    def encode(self, image, text):
        n = 4 + len(text) % 3
        g = torch.Generator().manual_seed(sum(text.encode()) + 1)
        tags = torch.tensor([1, 1] + [k % 2 for k in range(n - 2)], dtype=torch.long)
        return torch.randn(n, SPEC.text_dim, generator=g), tags


class _VAE:
    """Deterministic stand-in for the video VAE: 16x pooled frame means on the latent grid."""

    def encode(self, frames):
        t = packing.latents_of(frames.shape[0])
        x = F.avg_pool2d(frames.float().mean(-1)[:, None] / 255.0, 16)[:, 0]
        x = x[torch.linspace(0, frames.shape[0] - 1, t).round().long()]
        scale = torch.arange(1, 25, dtype=torch.float32).view(24, 1, 1, 1) / 24.0
        return (x[None] * scale)[None].to(torch.bfloat16)


@pytest.fixture
def base(tmp_path, monkeypatch):
    silence = tmp_path / "silence.safetensors"
    save_file({f"silence_bf16_t{a}": torch.randn(2, 32, a).to(torch.bfloat16)
               for a in {packing.audio_latents_of(f) for f in FRAMES}}, silence)
    monkeypatch.setattr(loading, "load_base", lambda base_dir, device, *, action_expert, decoder: (
        _model(action_expert), _Text(), _VAE()))
    monkeypatch.setattr(vga_35b_model_adapter, "default_device", lambda: "cpu")
    return str(silence)


def _adapter(silence, **kwargs):
    model_cfg = VGA35BModelConfig(base_dir="base", silence_latents=silence, lora_rank=4, **kwargs)
    return VGA35BAdapter(cfg=SimpleNamespace(model=model_cfg, hyperparams=SimpleNamespace(seed=0), data=None),
                        logger=None, model_type="vga_35b")


def _build(adapter):
    return adapter.create_model(None, None, adapter.build_model_config())


def _event(frames, seed, text="pick up the cup", with_actions=False, embodiment=3):
    g = torch.Generator().manual_seed(seed)
    actions = None
    if with_actions:
        slots = 2 * (frames - 1)
        dof_mask = torch.zeros(20)
        dof_mask[:14] = 1.0
        valid = torch.ones(slots, 20, dtype=torch.bool)
        valid[3, 2] = False
        actions = {"values": torch.randn(slots, 20, generator=g), "valid": valid, "dof_mask": dof_mask,
                   "embodiment": embodiment}
    identity = {"uid": f"episode-{seed}", "event_bounds": [0, 4 * frames], "frame_indices": list(range(frames)),
                "tagged_idx": 0, "group": "g0"}
    return {"video": torch.randint(0, 256, (frames, 64, 64, 3), generator=g, dtype=torch.uint8), "text": text,
            "text_pick": "orig", "identity": identity, "skip": 2, "episode_type": "domain_a",
            "layout": "triple_main_top", "canvas_hw": (64, 64), "tiles": {}, "topic": "robot/arm",
            "camera_raw_names": ["main", "wrist"], "actions": actions}


def _loss(adapter, model, batch):
    return adapter.extract_loss(adapter.forward(model, batch, global_step=3))


def test_video_lora_step(base):
    adapter = _adapter(base)
    model = _build(adapter)
    batch = {"events": [_event(5, 0), _event(9, 1, text="open the drawer")]}
    loss = _loss(adapter, model, batch)
    assert loss.dim() == 0 and torch.isfinite(loss)
    loss.backward()
    lora = {n for n, _ in model.named_parameters() if ".lora_" in n}
    assert {n for n, p in model.named_parameters() if p.grad is not None} == lora
    for name, p in model.named_parameters():
        assert p.requires_grad == (name in lora), name
        if name in lora:
            assert p.dtype == torch.float32, name
    assert torch.equal(_loss(adapter, model, batch), loss.detach())
    spec = {"boxes": {"triple_main_top": {"wrist": [[32, 0, 64, 64]]}}, "levels": {"wrist": 2.0}}
    weighted = _adapter(base, region_weight=spec)
    assert not torch.equal(_loss(weighted, model, batch), loss.detach())


def test_lora_init_is_seeded_by_module_name(base):
    dit = _build(_adapter(base, lora_init_seed=7)).dit
    for name, parts in (("stages.1.video.attn.qkv_proj", ("_q", "_k", "_v")),
                        ("token_refiner.blocks.0.mlp.fc1", ("",)), ("stages.0.video.mlp.fc2", ("",))):
        module = dit.get_submodule(name)
        seed = int.from_bytes(hashlib.sha256(f"7|{name}".encode()).digest()[:8], "little") & (2 ** 63 - 1)
        g = torch.Generator().manual_seed(seed)
        bound = 1.0 / math.sqrt(module.in_features)
        for part in parts:
            a = getattr(module, f"lora_A{part}")
            assert torch.equal(a, torch.empty(a.shape).uniform_(-bound, bound, generator=g)), name + part
    assert all(not p.any() for n, p in dit.named_parameters() if ".lora_B" in n)


def test_action_supervision_by_embodiment():
    # UMI needs one valid element; the other embodiments need every required element.
    assert vbatch._supervised(_event(5, 0, with_actions=True)["actions"])
    actions = _event(5, 0, with_actions=True, embodiment=0)["actions"]
    assert not vbatch._supervised(actions)
    actions["valid"][3, 2] = True
    assert vbatch._supervised(actions)


def test_action_expert_step(base, tmp_path):
    source = _model()
    inject_lora(source, 4, 4)
    lora = {n: torch.randn(p.shape) * 0.05 for n, p in source.named_parameters() if ".lora_" in n}
    save_file(lora, tmp_path / "video_lora.safetensors")
    adapter = _adapter(base, stage="action_expert", video_lora_path=str(tmp_path / "video_lora.safetensors"))
    model = _build(adapter)
    head = model.dit.action_final.action_out
    assert not head.weight.any() and not head.bias.any() and not model.dit.action_embodiment.weight.any()
    action = {n for n, _ in model.named_parameters() if loading.is_action(n.removeprefix("dit."))}
    for name, p in model.named_parameters():
        assert p.requires_grad == (name in action), name
    batch = {"events": [_event(5, 0, with_actions=True), _event(9, 1, text="open the drawer")]}
    loss = _loss(adapter, model, batch)
    assert loss.dim() == 0 and torch.isfinite(loss)
    loss.backward()
    grads = {n: p for n, p in model.named_parameters() if p.grad is not None}
    assert set(grads) == action and all(p.dtype == torch.float32 for p in grads.values())
    assert head.weight.grad.abs().sum() > 0
    # A non-UMI event with an invalid required element is not supervised.
    unsupervised = _event(5, 3, with_actions=True, embodiment=2)
    assert not vbatch.prepare({"events": [unsupervised]}, model.encoders, adapter.cfg.model, 0, 3).action_targets
    model.zero_grad(set_to_none=True)
    loss = _loss(adapter, model, {"events": [_event(5, 2)]})
    assert torch.isfinite(loss)
    loss.backward()
    assert {n for n, p in model.named_parameters() if p.grad is not None} == action


def _trainable_state(model):
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)


def test_save_trainable_only_and_resume(base, tmp_path):
    adapter = _adapter(base, save_trainable_only=True)
    assert adapter.save_trainable_only
    model = _build(adapter)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    optimizer, scheduler = _trainable_state(model)
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.ones_like(p)
    optimizer.step()
    scheduler.step()
    shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'process-group'}", rank=0, world_size=1,
    )
    try:
        for only in (True, False):
            ckpt = tmp_path / f"ckpt-{only}"
            ckpt.mkdir()
            checkpoint_io._save_fsdp2_full_state_dict(
                ckpt_path=str(ckpt), model=model, optimizer=optimizer, lr_scheduler=scheduler, is_main=True,
                log_fn=lambda *_: None, ema_shadow=shadow, save_trainable_only=only)
            saved = set(load_file(ckpt / "model.safetensors"))
            if only:
                assert saved == trainable
                assert set(load_file(ckpt / "model_ema.safetensors")) == trainable
            else:
                assert saved == {n for n, _ in model.named_parameters()}
        # A fresh run rebuilds the frozen weights and restores the trainable ones from the checkpoint.
        resumed = _build(adapter)
        with torch.no_grad():
            for p in resumed.parameters():
                if p.requires_grad:
                    p.zero_()
        resumed_optimizer, resumed_scheduler = _trainable_state(resumed)
        resumed_shadow = {}
        checkpoint_io._load_fsdp2_or_dmuon_full(
            checkpoint_path=str(tmp_path / "ckpt-True"), model=resumed, optimizer=resumed_optimizer,
            lr_scheduler=resumed_scheduler, is_dmuon=False, ws_mismatch=False, ema_shadow=resumed_shadow,
            require_optimizer_state=True, require_scheduler_state=True, require_ema_state=True,
            log_fn=lambda *_: None)
        for (name, p), q in zip(model.named_parameters(), resumed.parameters()):
            assert torch.equal(p, q), name
        assert set(resumed_shadow) == trainable
        assert all(torch.equal(resumed_shadow[n], shadow[n]) for n in trainable)
        state, resumed_state = optimizer.state_dict()["state"], resumed_optimizer.state_dict()["state"]
        assert state.keys() == resumed_state.keys()
        assert all(torch.equal(state[k]["exp_avg"], resumed_state[k]["exp_avg"]) for k in state)
        assert resumed_scheduler.last_epoch == scheduler.last_epoch
    finally:
        torch.distributed.destroy_process_group()


def test_unsupported_combinations_raise(base):
    with pytest.raises(ValueError, match="DMuon"):
        _build(_adapter(base)).convert_to_fsdp(mesh=None, mp_policy=None, use_dmuon=True)
    raw = yaml.safe_load((REPO / "configs/models/vga_35b/stage_a.yaml").read_text())
    assert _build_train_config(raw, source="stage_a").model.save_trainable_only
    raw["distributed"]["backend"] = "ddp"
    raw["hyperparams"]["ema_decay"] = None
    with pytest.raises(ValueError, match="save_trainable_only"):
        _build_train_config(raw, source="stage_a")


def test_seed_streams_regression():
    identity = {"uid": "ep-001", "event_bounds": [10, 42], "frame_indices": [10, 12, 14, 16, 18], "tagged_idx": 2,
                "group": "g1"}
    assert vbatch.stream_seed("prefix_history_sampler_v1", "noise", 7, 3, "ab") == 3238100747859699680
    assert vbatch.event_digest(identity) == "fe1a2e298b2f8bd2de16bd5866ba8cc7cfd216e396d82f59fcb99812539e199b"
    assert vbatch.text_dropped(5, 3, "ab", 0.5) is True
    assert vbatch.text_dropped(5, 6, "ab", 0.5) is False
    assert vbatch.shifted_sigma(123, 12.0) == (0.8346606492996216, 0.16533935070037842)


def test_export(tmp_path):
    source = _model(action_expert=False)
    inject_lora(source, 4, 4)
    names = [n for n, _ in source.named_parameters() if ".lora_" in n]
    state = {f"dit.{n}": torch.randn(p.shape) for n, p in source.named_parameters() if ".lora_" in n}
    state["dit.video_patch_proj.weight"] = torch.randn(SPEC.dim, 96)
    ckpt = tmp_path / "step"
    ckpt.mkdir()
    (ckpt / "config.yml").write_text(yaml.safe_dump({"model": {"stage": "video_lora", "lora_rank": 4}}))
    save_file(state, ckpt / "model_ema.safetensors")
    export.export(ckpt, tmp_path / "out", ema=True, dtype="bf16")
    out = load_file(tmp_path / "out" / "video_lora.safetensors")
    assert set(out) == set(names)
    for name, tensor in out.items():
        assert tensor.dtype == torch.bfloat16
        assert torch.equal(tensor, state[f"dit.{name}"].to(torch.bfloat16))
