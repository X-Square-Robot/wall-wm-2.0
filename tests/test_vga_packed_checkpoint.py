"""CPU checkpoint coverage for VGA packed attention and EMA serialization."""

import copy
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from dmuon import checkpoint as dmuon_checkpoint
from dmuon._backends.fsdp2 import DedicatedParam
from dmuon.checkpoint import get_model_state_dict, set_model_state_dict
from wall_x.trainer.fsdp_trainer import checkpoint_io
from wall_x.model.vga.checkpoint_layout import pack_state_dict, unpack_state_dict
from wall_x.model.vga.modeling.wan_dit import DiTBlock
from wall_x.trainer.fsdp_trainer.checkpoint_io import (
    _portable_ema_state,
    _pack_live_model_state,
    _prepare_model_state,
)


def _model(monkeypatch):
    monkeypatch.setenv("WALLX_CROSS_KV_PACKED", "1")
    return torch.nn.Sequential(
        DiTBlock(
            has_image_input=True,
            dim=8,
            num_heads=2,
            ffn_dim=16,
            enable_sp=False,
        )
    )


def test_ema_packed_parameters_override_legacy_checkpoint_values(monkeypatch):
    model = _model(monkeypatch)
    live = dict(model.named_parameters())
    shadow = {
        name: torch.full_like(parameter, 7 + index)
        for index, (name, parameter) in enumerate(live.items())
    }

    # FSDP2 gathers through state_dict(), whose VGA layout is already legacy.
    ema = _portable_ema_state(model, model.state_dict(), shadow)

    for name in (
        "0.self_attn.q.weight", "0.self_attn.k.weight", "0.self_attn.v.weight",
        "0.cross_attn.k.weight", "0.cross_attn.v.weight",
        "0.cross_attn.k_img.weight", "0.cross_attn.v_img.weight",
    ):
        assert name in ema
    assert "0.self_attn.qkv.weight" not in ema
    torch.testing.assert_close(
        torch.cat([ema[f"0.self_attn.{name}.weight"] for name in ("q", "k", "v")]),
        shadow["0.self_attn.qkv.weight"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        torch.cat([ema[f"0.cross_attn.{name}.bias"] for name in ("k", "v")]),
        shadow["0.cross_attn.kv.bias"],
        rtol=0,
        atol=0,
    )
    restored = _model(monkeypatch)
    restored.load_state_dict(ema, strict=True)
    for name, parameter in restored.named_parameters():
        torch.testing.assert_close(parameter, shadow[name], rtol=0, atol=0)


def test_dmuon_legacy_and_packed_roundtrip_preserves_all_live_names(monkeypatch):
    source = _model(monkeypatch)
    for parameter in source.parameters():
        torch.nn.init.uniform_(parameter, -1, 1)
    expected = dict(source.named_parameters())
    legacy = source.state_dict()
    packed = get_model_state_dict(source, cpu_offload=True, rank0_only=False)
    assert "0.self_attn.qkv.weight" in packed
    assert "0.self_attn.q.weight" not in packed
    portable = unpack_state_dict(packed, source)
    assert set(portable) == set(legacy)
    for name in legacy:
        torch.testing.assert_close(portable[name], legacy[name], rtol=0, atol=0)

    for state in (legacy, packed):
        restored = _model(monkeypatch)
        converted = _pack_live_model_state(
            restored,
            _prepare_model_state(
                restored, state, require_all=True, log_fn=lambda message: None,
            ),
        )
        assert set(converted) == {name for name, _ in restored.named_parameters()}
        set_model_state_dict(restored, converted)
        for name, parameter in restored.named_parameters():
            torch.testing.assert_close(parameter, expected[name], rtol=0, atol=0)


def test_dmuon_dedicated_placeholder_uses_saved_parameter_fqn(monkeypatch):
    source = _model(monkeypatch)
    with torch.no_grad():
        source[0].self_attn.qkv.weight.add_(3)
        source[0].self_attn.qkv.bias.add_(5)
    packed = get_model_state_dict(source, cpu_offload=True, rank0_only=False)
    model = _model(monkeypatch)
    group = SimpleNamespace(rank=lambda: 0, size=lambda: 1)
    monkeypatch.setattr(dmuon_checkpoint.dist, "get_global_rank", lambda _, rank: rank)
    dp = DedicatedParam(
        param=model[0].self_attn.qkv.weight,
        module=model[0].self_attn.qkv,
        param_name="weight",
        owner_rank=0,
        dp_group=group,
        device=torch.device("cpu"),
    )
    model._dedicated_states = [SimpleNamespace(group=SimpleNamespace(params=[dp]))]
    placeholder = model[0].self_attn.qkv.weight
    assert isinstance(placeholder, torch.nn.Parameter)
    assert placeholder.shape == (0,)
    expected = packed["0.self_attn.qkv.weight"].clone()
    expected_bias = packed["0.self_attn.qkv.bias"].clone()

    converted = _pack_live_model_state(
        model,
        _prepare_model_state(
            model, unpack_state_dict(packed, source), require_all=True, log_fn=lambda _: None,
        ),
    )
    dmuon_checkpoint.set_model_state_dict(model, converted)
    torch.testing.assert_close(dp._owned_data, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        model[0].self_attn.qkv.bias, expected_bias, rtol=0, atol=0
    )

    with pytest.raises(KeyError, match="missing trainable parameters.*0.modulation"):
        _prepare_model_state(
            model,
            {name: value for name, value in converted.items() if name != "0.modulation"},
            require_all=True,
            log_fn=lambda _: None,
        )


def test_weights_only_allows_absent_projection_but_rejects_partial_projection(monkeypatch):
    source = _model(monkeypatch)
    model = _model(monkeypatch)
    before = dict(model.named_parameters())
    state = _pack_live_model_state(
        model,
        _prepare_model_state(
            model,
            {name: value for name, value in source.state_dict().items()
             if not name.startswith("0.self_attn.")},
            require_all=False,
            log_fn=lambda _: None,
        ),
    )
    set_model_state_dict(model, state)
    for name, parameter in model.named_parameters():
        if name.startswith("0.self_attn."):
            torch.testing.assert_close(parameter, before[name])
        else:
            torch.testing.assert_close(parameter, dict(source.named_parameters())[name])

    partial = source.state_dict()
    partial = {
        "0.self_attn.q.weight": partial["0.self_attn.q.weight"],
        "0.self_attn.q.bias": partial["0.self_attn.q.bias"],
    }
    with pytest.raises(KeyError, match="incomplete legacy VGA projection"):
        _pack_live_model_state(model, _prepare_model_state(
            model, partial, require_all=False, log_fn=lambda _: None,
        ))


@pytest.mark.parametrize("projection_key", [
    "0.self_attn.qkv.bias",
    "0.self_attn.q.bias",
])
@pytest.mark.parametrize("ordinary", [False, True])
def test_weights_only_rejects_bias_only_without_partial_updates(
    tmp_path, monkeypatch, projection_key, ordinary
):
    source = _model(monkeypatch)
    model = _model(monkeypatch)
    before = {name: parameter.clone() for name, parameter in model.named_parameters()}
    checkpoint = tmp_path / "partial.safetensors"
    if projection_key in source.state_dict():
        value = source.state_dict()[projection_key]
    else:
        value = source[0].self_attn.qkv.bias[:source[0].self_attn.q.bias.numel()]
    save_file({projection_key: value}, str(checkpoint))

    with pytest.raises(KeyError, match="incomplete .* VGA projection"):
        checkpoint_io._load_weights_into_model(
            model=model,
            resume_config={"ckpt": str(checkpoint)},
            is_dmuon=not ordinary,
            model_class=None,
            log_fn=lambda _: None,
        )

    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("require_all", [False, True])
@pytest.mark.parametrize("packed_keys", [("weight", "bias"), ("bias",)])
def test_ambiguous_packed_and_legacy_projection_fails_before_updates(
    tmp_path, monkeypatch, require_all, packed_keys
):
    source = _model(monkeypatch)
    state = source.state_dict()
    for key in packed_keys:
        packed = torch.cat([
            state[f"0.self_attn.{component}.{key}"] for component in ("q", "k", "v")
        ])
        state[f"0.self_attn.qkv.{key}"] = torch.full_like(packed, 17)
    model = _model(monkeypatch)
    before = {name: parameter.clone() for name, parameter in model.named_parameters()}

    with pytest.raises(ValueError, match="both packed and legacy VGA projections"):
        _pack_live_model_state(
            model,
            _prepare_model_state(model, state, require_all=require_all, log_fn=lambda _: None),
        )

    checkpoint = tmp_path / "ambiguous.safetensors"
    save_file(state, str(checkpoint))
    for ordinary in (False, True):
        with pytest.raises(ValueError, match="both packed and legacy VGA projections"):
            checkpoint_io._load_weights_into_model(
                model=model,
                resume_config={"ckpt": str(checkpoint)},
                is_dmuon=not ordinary,
                model_class=None,
                log_fn=lambda _: None,
            )
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("projection_key", [
    "0.self_attn.qkv.bias",
    "0.self_attn.q.bias",
])
def test_direct_non_strict_load_rejects_partial_projection(monkeypatch, projection_key):
    source = _model(monkeypatch)
    state = source.state_dict()
    value = state.pop(projection_key, None)
    if value is None:
        value = source[0].self_attn.qkv.bias[:source[0].self_attn.q.bias.numel()]
    model = _model(monkeypatch)
    before = {name: parameter.clone() for name, parameter in model.named_parameters()}
    with pytest.raises(KeyError, match="incomplete .* VGA projection"):
        model.load_state_dict({projection_key: value}, strict=False)
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)


def test_direct_non_strict_load_rejects_packed_bias_with_legacy(monkeypatch):
    source = _model(monkeypatch)
    state = source.state_dict()
    state["0.self_attn.qkv.bias"] = torch.full_like(
        source[0].self_attn.qkv.bias, 17
    )
    with pytest.raises(ValueError, match="both packed and legacy VGA projections"):
        source.load_state_dict(state, strict=False)


def test_direct_multiblock_rejection_precedes_all_projection_updates(monkeypatch):
    monkeypatch.setenv("WALLX_CROSS_KV_PACKED", "1")
    source = torch.nn.ModuleList([
        DiTBlock(has_image_input=True, dim=8, num_heads=2, ffn_dim=16),
        DiTBlock(has_image_input=True, dim=8, num_heads=2, ffn_dim=16),
    ])
    state = source.state_dict()
    state["1.self_attn.qkv.weight"] = torch.full_like(
        source[1].self_attn.qkv.weight, 17
    )
    model = torch.nn.ModuleList([
        DiTBlock(has_image_input=True, dim=8, num_heads=2, ffn_dim=16),
        DiTBlock(has_image_input=True, dim=8, num_heads=2, ffn_dim=16),
    ])
    before = {name: parameter.clone() for name, parameter in model.named_parameters()}

    # Arbitrary parent containers go through the checkpoint boundary, which
    # validates the complete input before handing it to PyTorch's child loader.
    with pytest.raises(ValueError, match="both packed and legacy VGA projections"):
        _pack_live_model_state(
            model,
            _prepare_model_state(model, state, require_all=False, log_fn=lambda _: None),
        )

    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)


def test_direct_wan22_roots_reject_later_bad_projection_before_any_update():
    from wall_x.model.vga.modeling.wan_dit import WanModel
    from wall_x.model.vga.mot.action_tower import ActionTower

    models = [
        WanModel(
            dim=8, in_dim=48, out_dim=48, ffn_dim=16, text_dim=8,
            freq_dim=8, eps=1e-6, patch_size=(1, 2, 2), num_heads=2,
            num_layers=2, has_image_input=False, seperated_timestep=True,
            require_clip_embedding=False, require_vae_embedding=False,
            fuse_vae_embedding_in_latents=True, enable_sp=False,
        ),
        ActionTower(
            hidden_dim=8, action_dim=20, ffn_dim=16, text_dim=8,
            freq_dim=8, eps=1e-6, num_heads=2, attn_head_dim=4,
            num_layers=2, obs_patch_dim=192, has_cross_attn=False,
        ),
    ]
    for model in models:
        state = {name: value.clone() + 3 for name, value in model.state_dict().items()}
        packed_name = next(
            name for name in state if name.endswith("self_attn.q.weight")
        ).removesuffix("q.weight") + "qkv.weight"
        block = model.get_submodule(packed_name.removesuffix(".weight"))
        state[packed_name] = torch.full_like(block.weight, 19)
        before = {name: parameter.clone() for name, parameter in model.named_parameters()}

        with pytest.raises(ValueError, match="both packed and legacy VGA projections"):
            model.load_state_dict(state, strict=False)

        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)


def test_rcm_objective_rejects_later_bad_projection_before_any_update():
    from wall_x.model.vga.modeling.wan_dit import WanModel
    from wall_x.model.vga.mot.distillation.module import MoTVideo
    from wall_x.model.vga.mot.distillation.rcm import StudentObjective

    dit = WanModel(
        dim=8, in_dim=48, out_dim=48, ffn_dim=16, text_dim=8,
        freq_dim=8, eps=1e-6, patch_size=(1, 2, 2), num_heads=2,
        num_layers=2, has_image_input=False, seperated_timestep=True,
        require_clip_embedding=False, require_vae_embedding=False,
        fuse_vae_embedding_in_latents=True, enable_sp=False,
    )
    model = StudentObjective(MoTVideo(dit), config=SimpleNamespace())
    state = {name: value.clone() + 3 for name, value in model.state_dict().items()}
    packed_name = next(
        name for name in state if name.endswith("self_attn.q.weight")
    ).removesuffix("q.weight") + "qkv.weight"
    block = model.get_submodule(packed_name.removesuffix(".weight"))
    state[packed_name] = torch.full_like(block.weight, 19)
    before = {name: parameter.clone() for name, parameter in model.named_parameters()}

    with pytest.raises(ValueError, match="both packed and legacy VGA projections"):
        model.load_state_dict(state, strict=True)

    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)


def test_rcm_component_and_legacy_resume_reject_before_updates(tmp_path):
    from wall_x.model.vga.modeling.wan_dit import WanModel
    from wall_x.model.vga.mot.distillation.module import MoTVideo
    from wall_x.model.vga.mot.distillation.rcm import StudentObjective
    from wall_x.trainer.adapters.vga_rcm_adapter import VGARCMAdapter

    def objective():
        dit = WanModel(
            dim=8, in_dim=48, out_dim=48, ffn_dim=16, text_dim=8,
            freq_dim=8, eps=1e-6, patch_size=(1, 2, 2), num_heads=2,
            num_layers=2, has_image_input=False, seperated_timestep=True,
            require_clip_embedding=False, require_vae_embedding=False,
            fuse_vae_embedding_in_latents=True, enable_sp=False,
        )
        return StudentObjective(MoTVideo(dit), config=SimpleNamespace())

    model = objective()
    state = {name: value.clone() + 3 for name, value in model.state_dict().items()}
    packed_name = next(
        name for name in state if name.endswith("self_attn.q.weight")
    ).removesuffix("q.weight") + "qkv.weight"
    block = model.get_submodule(packed_name.removesuffix(".weight"))
    state[packed_name] = torch.full_like(block.weight, 19)
    save_file(state, str(tmp_path / "student.safetensors"))
    for kind in ("optimizer", "scheduler", "rng", "data"):
        torch.save({}, tmp_path / f"student_{kind}.pt")
    # The mocked manifest validator exempts these required files. Keep the
    # fixture complete so it reaches the packed/legacy projection guard.
    torch.save(checkpoint_io._collect_rng_state(),
               tmp_path / "rng_state_rank_0.pt")
    torch.save({"mode": "prepared", "epoch": 0, "sampler": {}},
               tmp_path / "data_rank_0.pt")
    for name in ("components.json", "config.yml", "sampling.json"):
        (tmp_path / name).write_text("{}")
    (tmp_path / "COMPLETED").write_text("2\n")
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(
            checkpoint_io,
            "validate_training_components_checkpoint",
            lambda _path, **kwargs: {},
        )
        components = SimpleNamespace(
            models={"student": model}, identity={}, sampling={},
            data=SimpleNamespace(),
        )
        before = {name: parameter.clone() for name, parameter in model.named_parameters()}
        with pytest.raises(ValueError, match="both packed and legacy VGA projections"):
            checkpoint_io.load_training_components(
                tmp_path,
                components=components,
                optimizers={"student": SimpleNamespace()},
                schedulers={"student": SimpleNamespace()},
            )
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
    finally:
        monkeypatch.undo()

    legacy = objective()
    before = {name: parameter.clone() for name, parameter in legacy.named_parameters()}
    partial = {key: state[key] for key in (
        "net.dit.patch_embedding.weight",
        "net.dit.blocks.0.self_attn.q.weight",
        "net.dit.blocks.0.self_attn.q.bias",
    )}
    torch.save(
        {
            "format_version": 1,
            "identity": {"fixture": "tiny"},
            "ranks": [{}],
            "optimizers": [{}, {}],
            "student": partial,
            "fake": {},
        },
        tmp_path / "legacy.pt",
    )
    legacy_components = SimpleNamespace(
        models={"student": legacy, "fake": objective()},
        identity={"fixture": "tiny"},
    )
    with pytest.raises(KeyError, match="missing trainable parameters"):
        VGARCMAdapter(cfg=None).load_legacy_training_checkpoint(
            tmp_path / "legacy.pt",
            legacy_components,
            optimizers={"student": SimpleNamespace(), "fake": SimpleNamespace()},
        )
    for name, parameter in legacy.named_parameters():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)


def test_rcm_invalid_later_component_leaves_all_training_state_unchanged(
    tmp_path, monkeypatch
):
    from wall_x.model.vga.modeling.wan_dit import WanModel
    from wall_x.model.vga.mot.distillation.module import MoTVideo
    from wall_x.model.vga.mot.distillation.rcm import StudentObjective
    from wall_x.trainer.adapters.vga_rcm_adapter import VGARCMAdapter

    def objective():
        dit = WanModel(
            dim=8, in_dim=48, out_dim=48, ffn_dim=16, text_dim=8,
            freq_dim=8, eps=1e-6, patch_size=(1, 2, 2), num_heads=2,
            num_layers=2, has_image_input=False, seperated_timestep=True,
            require_clip_embedding=False, require_vae_embedding=False,
            fuse_vae_embedding_in_latents=True, enable_sp=False,
        )
        return StudentObjective(MoTVideo(dit), config=SimpleNamespace())

    models = {name: objective() for name in ("student", "fake")}
    states = {
        name: {key: value.clone() + 3 for key, value in model.state_dict().items()}
        for name, model in models.items()
    }
    packed_name = next(
        name for name in states["fake"] if name.endswith("self_attn.q.weight")
    ).removesuffix("q.weight") + "qkv.weight"
    block = models["fake"].get_submodule(packed_name.removesuffix(".weight"))
    states["fake"][packed_name] = torch.full_like(block.weight, 19)

    class RecordingState:
        def __init__(self):
            self.loaded = False

        def load_state_dict(self, state):
            self.loaded = True

        def state_dict(self):
            return {"state": {}, "param_groups": []}

    def assert_unchanged(parameters, loaders):
        for name, parameter in models["student"].named_parameters():
            torch.testing.assert_close(parameter, parameters[name], rtol=0, atol=0)
        for name, parameter in models["fake"].named_parameters():
            torch.testing.assert_close(parameter, parameters["fake." + name], rtol=0, atol=0)
        assert not any(loader.loaded for loader in loaders)

    monkeypatch.setattr(
        checkpoint_io, "validate_training_components_checkpoint",
        lambda _path, **kwargs: {"counters": {"student": 2, "fake": 3}},
    )
    for name in models:
        save_file(states[name], str(tmp_path / f"{name}.safetensors"))
        for kind in ("optimizer", "scheduler"):
            torch.save({}, tmp_path / f"{name}_{kind}.pt")
    torch.save(checkpoint_io._collect_rng_state(),
               tmp_path / "rng_state_rank_0.pt")
    torch.save({"mode": "prepared", "epoch": 0, "sampler": {}},
               tmp_path / "data_rank_0.pt")
    optimizers = {name: RecordingState() for name in models}
    schedulers = {name: RecordingState() for name in models}
    before = {
        prefix + name: parameter.clone()
        for prefix, model in (("", models["student"]), ("fake.", models["fake"]))
        for name, parameter in model.named_parameters()
    }
    with pytest.raises(ValueError, match="both packed and legacy VGA projections"):
        checkpoint_io.load_training_components(
            tmp_path,
            components=SimpleNamespace(
                models=models, identity={}, sampling={}, data=RecordingState(),
            ),
            optimizers=optimizers,
            schedulers=schedulers,
        )
    assert_unchanged(before, [*optimizers.values(), *schedulers.values()])

    legacy_optimizers = {name: RecordingState() for name in models}
    torch.save(
        {
            "format_version": 1,
            "identity": {"fixture": "tiny"},
            "ranks": [{"data": {}, "rng": {}}],
            "optimizers": [
                {"state": {}, "param_groups": []},
                {"state": {}, "param_groups": []},
            ],
            **states,
        },
        tmp_path / "legacy.pt",
    )
    data = RecordingState()
    with pytest.raises(ValueError, match="both packed and legacy VGA projections"):
        VGARCMAdapter(cfg=None).load_legacy_training_checkpoint(
            tmp_path / "legacy.pt",
            SimpleNamespace(models=models, identity={"fixture": "tiny"}, data=data),
            legacy_optimizers,
        )
    assert_unchanged(before, [*legacy_optimizers.values(), data])


@pytest.mark.parametrize("damage", [None, "unexpected", "shape", "dtype"])
def test_real_packed_component_restore_uses_portable_preflight_namespace(
    tmp_path, monkeypatch, damage
):
    from safetensors.torch import load_file
    from wall_x.config.hyperparams_config import AdamWConfig
    from wall_x.model.vga.modeling.wan_dit import WanModel
    from wall_x.model.vga.mot.action_tower import ActionTower
    from wall_x.model.vga.mot.distillation.config import RCMConfig
    from wall_x.model.vga.mot.distillation.module import MoTVideo
    from wall_x.model.vga.mot.distillation.rcm import StudentObjective
    from wall_x.trainer.fsdp_trainer.train_step import TrainingComponents
    from wall_x.trainer.optimizer import get_optimizer
    from wall_x.trainer.scheduler.scheduler import get_scheduler

    def models():
        dit = WanModel(
            dim=8, in_dim=48, out_dim=48, ffn_dim=16, text_dim=8,
            freq_dim=8, eps=1e-6, patch_size=(1, 2, 2), num_heads=2,
            num_layers=1, has_image_input=False, seperated_timestep=True,
            require_clip_embedding=False, require_vae_embedding=False,
            fuse_vae_embedding_in_latents=True, enable_sp=False,
        )
        return {
            "student": StudentObjective(MoTVideo(dit), config=RCMConfig()),
            "fake": ActionTower(
                hidden_dim=8, action_dim=20, ffn_dim=16, text_dim=8,
                freq_dim=8, eps=1e-6, num_heads=2, attn_head_dim=4,
                num_layers=1, obs_patch_dim=192, has_cross_attn=False,
            ),
        }

    class Cursor:
        def __init__(self):
            self.index = 0

        def state_dict(self):
            return {"mode": "prepared", "index": self.index}

        def load_state_dict(self, state):
            self.index = state["index"]

    def components():
        networks = models()
        opt = AdamWConfig(
            betas=(0., .999), fused=False, foreach=False,
            enable_grad_clip=False,
        )
        comp = TrainingComponents(
            networks, {name: opt for name in networks}, "student", Cursor(),
            {"fixture": "tiny"},
        )
        opts = {
            name: get_optimizer("adamw", model, opt_cfg=opt)
            for name, model in networks.items()
        }
        sched = {
            name: get_scheduler(
                optimizer=optimizer, lr_scheduler_type="constant",
                num_warmup_steps=0,
            )
            for name, optimizer in opts.items()
        }
        return comp, opts, sched

    monkeypatch.setenv("WALLX_CROSS_KV_PACKED", "1")
    source, opts, sched = components()
    with torch.no_grad():
        for model in source.models.values():
            for index, parameter in enumerate(model.parameters()):
                parameter.add_(3 + index * 0.001)
    source.data.index = 7
    path = tmp_path / "step"
    checkpoint_io.save_training_components(
        path, components=source, optimizers=opts, schedulers=sched,
        counters={"student": 1, "fake": 2}, config={},
    )
    saved = {
        name: {key: value.clone() for key, value in model.state_dict().items()}
        for name, model in source.models.items()
    }
    assert all(".qkv." not in key for state in saved.values() for key in state)
    saved_opts = {name: copy.deepcopy(opt.state_dict()) for name, opt in opts.items()}
    saved_sched = {name: copy.deepcopy(s.state_dict()) for name, s in sched.items()}
    saved_rng = torch.get_rng_state().clone()

    if damage is not None:
        state = load_file(str(path / "fake.safetensors"))
        if damage == "unexpected":
            state["unexpected.weight"] = torch.zeros(1)
            error = "unexpected model state keys"
        else:
            key = next(key for key in state if key.endswith("self_attn.q.weight"))
            if damage == "shape":
                state[key] = torch.zeros((1, *state[key].shape), dtype=state[key].dtype)
                error = "shape mismatches"
            else:
                state[key] = state[key].to(torch.float64)
                error = "dtype mismatches"
        save_file(state, str(path / "fake.safetensors"))
        manifest = json.loads((path / "components.json").read_text())
        manifest["files"]["fake.safetensors"] = (
            path / "fake.safetensors").stat().st_size
        (path / "components.json").write_text(json.dumps(manifest))

    restored, ropts, rsched = components()
    before = {
        name: {key: value.clone() for key, value in model.state_dict().items()}
        for name, model in restored.models.items()
    }
    before_opts = {name: copy.deepcopy(opt.state_dict()) for name, opt in ropts.items()}
    before_sched = {name: copy.deepcopy(s.state_dict()) for name, s in rsched.items()}
    torch.rand(1)
    before_rng = torch.get_rng_state().clone()
    if damage is not None:
        with pytest.raises(ValueError, match=error):
            checkpoint_io.load_training_components(
                path, components=restored, optimizers=ropts, schedulers=rsched,
            )
        assert restored.data.index == 0
        assert torch.equal(torch.get_rng_state(), before_rng)
    else:
        assert checkpoint_io.load_training_components(
            path, components=restored, optimizers=ropts, schedulers=rsched,
        ) == {"student": 1, "fake": 2}
        assert restored.data.index == 7
        assert torch.equal(torch.get_rng_state(), saved_rng)
    for name, model in restored.models.items():
        expected = before if damage is not None else saved
        assert set(model.state_dict()) == set(expected[name])
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, expected[name][key], rtol=0, atol=0)
    for name in ropts:
        assert ropts[name].state_dict() == (before_opts if damage else saved_opts)[name]
        assert rsched[name].state_dict() == (before_sched if damage else saved_sched)[name]


def test_action_transformer_root_rejects_later_bad_projection_before_any_update():
    from wall_x.model.vga.modeling.wan_action import ActionTransformer

    model = ActionTransformer(
        dim=8, num_heads=2, num_layers=2, ffn_dim=16,
        action_dim=20, action_embed_dim=8,
    )
    state = {name: value.clone() + 3 for name, value in model.state_dict().items()}
    packed_name = next(
        name for name in state if name.endswith("self_attn.q.weight")
    ).removesuffix("q.weight") + "qkv.weight"
    block = model.get_submodule(packed_name.removesuffix(".weight"))
    state[packed_name] = torch.full_like(block.weight, 19)
    before = {name: parameter.clone() for name, parameter in model.named_parameters()}

    with pytest.raises(ValueError, match="both packed and legacy VGA projections"):
        model.load_state_dict(state, strict=True)

    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)


def test_unwrapped_directory_resume_is_complete_and_restores_packed_values(
    tmp_path, monkeypatch
):
    source = _model(monkeypatch)
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.add_(4)
    save_file(source.state_dict(), str(tmp_path / "model.safetensors"))
    torch.save(
        {
            "torch": torch.get_rng_state(),
            "numpy": __import__("numpy").random.get_state(),
            "python": __import__("random").getstate(),
        },
        tmp_path / "rng_state_rank_0.pt",
    )
    model = _model(monkeypatch)
    checkpoint_io.resume_from_checkpoint(
        model=model,
        optimizer=None,
        lr_scheduler=None,
        resume_config={"ckpt": str(tmp_path)},
        rank=0,
        log_fn=lambda _: None,
    )
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, dict(source.named_parameters())[name])

    partial = _model(monkeypatch)
    before = {name: parameter.clone() for name, parameter in partial.named_parameters()}
    state = source.state_dict()
    del state["0.self_attn.k.bias"]
    save_file(state, str(tmp_path / "model.safetensors"))
    with pytest.raises(KeyError, match="missing trainable parameters.*0.self_attn.k.bias"):
        checkpoint_io.resume_from_checkpoint(
            model=partial,
            optimizer=None,
            lr_scheduler=None,
            resume_config={"ckpt": str(tmp_path)},
            rank=0,
            log_fn=lambda _: None,
        )
    for name, parameter in partial.named_parameters():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)


def test_fsdp2_full_resume_applies_live_model_and_ema_values(tmp_path, monkeypatch):
    model = _model(monkeypatch)
    saved = _model(monkeypatch)
    ema = _model(monkeypatch)
    with torch.no_grad():
        for parameter in saved.parameters():
            parameter.add_(3)
        for parameter in ema.parameters():
            parameter.add_(7)
    save_file(saved.state_dict(), str(tmp_path / "model.safetensors"))
    save_file(ema.state_dict(), str(tmp_path / "model_ema.safetensors"))
    shadow = {}
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'process-group'}", rank=0, world_size=1,
    )
    try:
        checkpoint_io._load_fsdp2_or_dmuon_full(
            checkpoint_path=str(tmp_path), model=model, optimizer=None,
            lr_scheduler=None, is_dmuon=False, ws_mismatch=False, ema_shadow=shadow,
            require_optimizer_state=False, require_scheduler_state=False,
            require_ema_state=True, log_fn=lambda _: None,
        )
    finally:
        torch.distributed.destroy_process_group()

    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, dict(saved.named_parameters())[name])
        torch.testing.assert_close(shadow[name], dict(ema.named_parameters())[name])


def test_fsdp2_legacy_trainable_completeness(monkeypatch):
    model = _model(monkeypatch)
    converted = _prepare_model_state(
        model, model.state_dict(), require_all=True, log_fn=lambda _: None
    )
    model.load_state_dict(converted, strict=True)
    missing = model.state_dict()
    del missing["0.modulation"]
    with pytest.raises(KeyError, match="missing trainable parameters.*0.modulation"):
        _prepare_model_state(model, missing, require_all=True, log_fn=lambda _: None)


def test_fsdp2_full_resume_rejects_missing_model_or_trainable_tensor(tmp_path, monkeypatch):
    model = _model(monkeypatch)
    monkeypatch.setattr(checkpoint_io, "_without_pi0_joint_layer_alias_modules", lambda _: __import__("contextlib").nullcontext())
    monkeypatch.setattr(checkpoint_io, "set_model_state_dict", lambda *_, **__: None)

    def resume():
        checkpoint_io._load_fsdp2_or_dmuon_full(
            checkpoint_path=str(tmp_path), model=model, optimizer=None,
            lr_scheduler=None, is_dmuon=False, ws_mismatch=False, ema_shadow=None,
            require_optimizer_state=False, require_scheduler_state=False,
            require_ema_state=False, log_fn=lambda _: None,
        )

    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        resume()
    state = model.state_dict()
    del state["0.modulation"]
    save_file(state, str(tmp_path / "model.safetensors"))
    with pytest.raises(KeyError, match="missing trainable parameters.*0.modulation"):
        resume()


    model = _model(monkeypatch)
    state = model.state_dict()
    del state["0.self_attn.k.weight"]

    with pytest.raises(KeyError, match="incomplete legacy VGA projection"):
        pack_state_dict(state, model)
    state["0.self_attn.k.weight"] = torch.zeros_like(model[0].self_attn.k.weight)
    del state["0.modulation"]
    with pytest.raises(KeyError, match="missing trainable parameters"):
        _prepare_model_state(
            model, state, require_all=True, log_fn=lambda message: None,
        )


def test_dmuon_allows_deliberately_frozen_checkpoint_exclusions(monkeypatch):
    model = _model(monkeypatch)
    model[0].cross_attn.requires_grad_(False)
    state = {
        name: value for name, value in model.state_dict().items()
        if not name.startswith("0.cross_attn.")
    }

    converted = _prepare_model_state(
        model, state, require_all=True, log_fn=lambda message: None,
    )

    assert not any(name.startswith("0.cross_attn.") for name in converted)
    set_model_state_dict(model, converted)


def test_non_vga_checkpoint_layout_is_unchanged():
    model = torch.nn.Linear(3, 2)
    state = model.state_dict()

    assert unpack_state_dict(state, model) == state
    assert pack_state_dict(state, model) == state
