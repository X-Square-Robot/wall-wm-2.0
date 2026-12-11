import copy
from dataclasses import asdict
import json
import numpy as np
from types import SimpleNamespace

import pytest
import torch

from wall_x.config.hyperparams_config import AdamWConfig
from wall_x.config.loader import _build_train_config
from wall_x.model.vga.mot.distillation.config import RCMConfig
from wall_x.model.vga.mot.distillation.rcm import FakeObjective, StudentObjective
from wall_x.trainer.adapters import ADAPTER_REGISTRY, resolve_adapter_class
from wall_x.trainer.adapters.vga_rcm_adapter import VGARCMAdapter
from wall_x.trainer.fsdp_trainer import checkpoint_io
from wall_x.trainer.fsdp_trainer.train_step import TrainingComponents, update
from wall_x.trainer.optimizer import get_optimizer
from wall_x.trainer.scheduler.scheduler import get_scheduler
from tests.vga.rcm.test_objectives import ToyVelocity, toy_batch


@pytest.mark.parametrize("fail", [False, True])
def test_frozen_inputs_uses_scoped_native_backend(monkeypatch, fail):
    from wall_x.model.core.ops.execution import native_ops_enabled
    from wall_x.model.vga.mot.distillation.module import FrozenInputs

    encoder = FrozenInputs.__new__(FrozenInputs)
    raw = object()

    def encode(value):
        assert value is raw and native_ops_enabled()
        assert not torch.is_grad_enabled()
        if fail:
            raise RuntimeError("encoding failed")
        return value

    monkeypatch.setattr(encoder, "_encode", encode)
    assert not native_ops_enabled()
    if fail:
        with pytest.raises(RuntimeError, match="encoding failed"):
            encoder(raw)
    else:
        assert encoder(raw) is raw
    assert not native_ops_enabled()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
@pytest.mark.parametrize("name,step", [("student", 0), ("student", 3), ("fake", 0), ("fake", 3)])
def test_no_grad_history_reuse_preserves_losses_gradients_and_rng(name, step, device):
    from tests.vga.rcm.test_objectives import tiny_video, tiny_inputs
    from wall_x.model.vga.mot.distillation.module import prepare_batch

    batch = prepare_batch(tiny_inputs(device))
    teacher = tiny_video(device).eval().requires_grad_(False)
    recipe = RCMConfig(tangent_warmup=0)
    original = StudentObjective(copy.deepcopy(teacher).train().requires_grad_(True), recipe) if name == "student" else FakeObjective(copy.deepcopy(teacher).train().requires_grad_(True), recipe)
    cached = copy.deepcopy(original)
    cached.net.cache_inference_history = True
    other = copy.deepcopy(teacher).train().requires_grad_(True)
    def run(model):
        torch.manual_seed(751)
        result = model(batch, teacher, other, step) if name == "student" else model(batch, other, step)
        loss = result[0] if isinstance(result, tuple) else result
        loss.backward()
        return loss.detach(), torch.get_rng_state()
    expected, rng = run(original)
    actual, after = run(cached)
    assert torch.equal(expected, actual)
    assert torch.equal(rng, after)
    for p, q in zip(original.parameters(), cached.parameters()):
        assert torch.equal(p.grad, q.grad)
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is None for p in other.parameters())


class Cursor:
    def __init__(self):
        self.index = 0

    def state_dict(self):
        return {"mode": "prepared", "index": self.index}

    def load_state_dict(self, state):
        self.index = state["index"]


def components():
    config = RCMConfig(tangent_warmup=0)
    models = dict(student=StudentObjective(ToyVelocity(), config),
                  fake=FakeObjective(ToyVelocity(), config),
                  teacher=ToyVelocity().requires_grad_(False))
    opt = AdamWConfig(betas=(0., .999), fused=False, foreach=False, enable_grad_clip=False)
    comp = TrainingComponents(models, {"student": opt, "fake": opt}, "student", Cursor(),
                              {"teacher": "fixture", "config": asdict(config)}, {"steps": 4})
    opts = {name: get_optimizer("adamw", models[name], opt_cfg=opt)
            for name in ("student", "fake")}
    sched = {name: get_scheduler(optimizer=op, lr_scheduler_type="constant", num_warmup_steps=0)
             for name, op in opts.items()}
    return comp, opts, sched


def cycle(comp, opts, sched):
    batch = toy_batch()
    update(comp.models["fake"](batch, comp.models["student"].net, 0), comp.models["fake"], opts["fake"])
    loss, _ = comp.models["student"](batch, comp.models["teacher"], comp.models["fake"].net, 0)
    update(loss, comp.models["student"], opts["student"])
    for scheduler in sched.values():
        scheduler.step()
    comp.data.index += 2


def test_component_checkpoint_replays_real_streaming_successor(tmp_path, monkeypatch):
    from wall_x.data import DataBundle
    from wall_x.data.backends.x2robot_v2.build import load_x2robot_v2
    from wall_x.trainer.utils.batch_stream import DatasetStream
    from tests.test_streaming_conveyor_build import config, processor, stop

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    cfg = config(tmp_path)
    wrapper, loader, _ = load_x2robot_v2(cfg, rank=0, world_size=1)
    dataset = wrapper._v2_dataset
    dataset._processors["stub"] = processor
    dataset._pipeline_order = ("stub",)
    comp, opts, sched = components()
    bundle = DataBundle(dataset=wrapper, train_loader=loader, train_iters=10)
    comp.data = DatasetStream(bundle, {"cursor_replay_exact": False})
    path = tmp_path / "component-step"
    try:
        checkpoint_io.save_training_components(
            path, components=comp, optimizers=opts, schedulers=sched,
            counters={"student": 1, "fake": 1}, config={}, loader=loader,
            checkpoint_timeout_s=10)
        expected = [next(iter(loader)) for _ in range(2)]
    finally:
        stop(wrapper, loader)

    ctx = SimpleNamespace(resume_state={"training_checkpoint": str(path / "streaming")})
    wrapper, restored_loader, _ = load_x2robot_v2(cfg, ctx=ctx, rank=0, world_size=1)
    dataset = wrapper._v2_dataset
    dataset._processors["stub"] = processor
    dataset._pipeline_order = ("stub",)
    restored, ropts, rsched = components()
    bundle = DataBundle(dataset=wrapper, train_loader=restored_loader, train_iters=10)
    restored.data = DatasetStream(
        bundle, {"cursor_replay_exact": False},
        exact_checkpoint=str(path / "streaming"))
    try:
        counters = checkpoint_io.load_training_components(
            path, components=restored, optimizers=ropts, schedulers=rsched)
        assert counters == {"student": 1, "fake": 1}
        actual = [next(iter(restored_loader)) for _ in range(2)]
        for got, want in zip(actual, expected):
            assert got["path"] == want["path"]
            assert np.array_equal(got["anchor"], want["anchor"])
            assert np.array_equal(got["x"], want["x"])
    finally:
        stop(wrapper, restored_loader)


@pytest.mark.parametrize("failure", ["model", "publish", "rename"])
def test_component_save_failure_releases_stream_and_retains_unpublished_staging(
        tmp_path, monkeypatch, failure):
    from tests.test_checkpoint_progress import _CaptureLoader
    from x2robot_dataset_v2.streaming.checkpoint_io import TRAINING_COMPLETE

    comp, opts, sched = components()
    loader = _CaptureLoader()
    path = tmp_path / "component-step"
    stage = path.with_name(path.name + ".incomplete")

    def reject(*args, **kwargs):
        raise OSError(f"Injected {failure} failure")

    if failure == "model":
        monkeypatch.setattr(checkpoint_io, "save_file", reject)
    elif failure == "publish":
        monkeypatch.setattr(checkpoint_io, "_publish_streaming_checkpoint", reject)
    else:
        original_replace = checkpoint_io.os.replace

        def reject_checkpoint_rename(source, destination):
            if str(destination) == str(path):
                raise OSError("Injected rename failure")
            return original_replace(source, destination)

        monkeypatch.setattr(checkpoint_io.os, "replace", reject_checkpoint_rename)
    with pytest.raises(OSError, match="Injected"):
        checkpoint_io.save_training_components(
            path, components=comp, optimizers=opts, schedulers=sched,
            counters={"student": 1, "fake": 1}, config={}, loader=loader)
    assert loader.resumed == 1
    assert not path.exists()
    assert stage.is_dir()
    assert not (stage / TRAINING_COMPLETE).exists()


def test_component_exact_preflight_precedes_model_optimizer_and_rng_restore(
        tmp_path):
    from tests.test_checkpoint_progress import _CaptureLoader
    from x2robot_dataset_v2.streaming.checkpoint_io import TRAINING_COMPLETE

    comp, opts, sched = components()
    cycle(comp, opts, sched)
    loader = _CaptureLoader()
    comp.data.bundle = SimpleNamespace(dataset=SimpleNamespace(
        get_train_dataloader=lambda: loader), train_loader=loader)
    comp.data.exact_checkpoint = str(tmp_path / "step" / "streaming")
    path = tmp_path / "step"
    checkpoint_io.save_training_components(
        path, components=comp, optimizers=opts, schedulers=sched,
        counters={"student": 1, "fake": 1}, config={}, loader=loader)

    restored, ropts, rsched = components()
    loader.num_workers = 4
    loader.conveyor.num_workers = 4
    expected_rng = torch.get_rng_state()
    model_before = copy.deepcopy(restored.models["student"].state_dict())
    optimizer_before = copy.deepcopy(ropts["student"].state_dict())
    scheduler_before = copy.deepcopy(rsched["student"].state_dict())
    (path / TRAINING_COMPLETE).unlink()
    with pytest.raises(ValueError, match="fully published"):
        checkpoint_io.load_training_components(
            path, components=restored, optimizers=ropts, schedulers=rsched)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    for name, value in restored.models["student"].state_dict().items():
        assert torch.equal(value, model_before[name])
    assert ropts["student"].state_dict() == optimizer_before
    assert rsched["student"].state_dict() == scheduler_before
    assert restored.data.index == 0


def test_component_cursor_preflight_precedes_model_optimizer_and_rng_restore(tmp_path):
    comp, opts, sched = components()
    cycle(comp, opts, sched)
    path = tmp_path / "step"
    checkpoint_io.save_training_components(
        path, components=comp, optimizers=opts, schedulers=sched,
        counters={"student": 1, "fake": 1}, config={})
    restored, ropts, rsched = components()
    before = {name: copy.deepcopy(model.state_dict())
              for name, model in restored.models.items()}
    optimizer_before = copy.deepcopy(ropts["student"].state_dict())
    scheduler_before = copy.deepcopy(rsched["student"].state_dict())
    rng_before = torch.get_rng_state()
    data_state = torch.load(path / "data_rank_0.pt", weights_only=False)
    data_state["mode"] = "incompatible"
    import io
    payload = io.BytesIO()
    torch.save(data_state, payload)
    (path / "data_rank_0.pt").write_bytes(payload.getvalue())
    manifest = json.loads((path / "components.json").read_text())
    manifest["files"]["data_rank_0.pt"] = len(payload.getvalue())
    (path / "components.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="different data mode"):
        checkpoint_io.load_training_components(
            path, components=restored, optimizers=ropts, schedulers=rsched)
    for name, model in restored.models.items():
        assert all(torch.equal(value, before[name][key])
                   for key, value in model.state_dict().items())
    assert ropts["student"].state_dict() == optimizer_before
    assert rsched["student"].state_dict() == scheduler_before
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert restored.data.index == 0


def test_component_torch_rng_preflight_precedes_training_state_restore(tmp_path):
    comp, opts, sched = components()
    cycle(comp, opts, sched)
    path = tmp_path / "step"
    checkpoint_io.save_training_components(
        path, components=comp, optimizers=opts, schedulers=sched,
        counters={"student": 1, "fake": 1}, config={})
    restored, ropts, rsched = components()
    before = {name: copy.deepcopy(model.state_dict())
              for name, model in restored.models.items()}
    optimizer_before = copy.deepcopy(ropts["student"].state_dict())
    scheduler_before = copy.deepcopy(rsched["student"].state_dict())
    rng_before = torch.get_rng_state()
    rng_state = torch.load(path / "rng_state_rank_0.pt", weights_only=False)
    rng_state["torch"] = torch.empty(0, dtype=torch.uint8)
    import io
    payload = io.BytesIO()
    torch.save(rng_state, payload)
    (path / "rng_state_rank_0.pt").write_bytes(payload.getvalue())
    manifest = json.loads((path / "components.json").read_text())
    manifest["files"]["rng_state_rank_0.pt"] = len(payload.getvalue())
    (path / "components.json").write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="RNG state size"):
        checkpoint_io.load_training_components(
            path, components=restored, optimizers=ropts, schedulers=rsched)
    for name, model in restored.models.items():
        assert all(torch.equal(value, before[name][key])
                   for key, value in model.state_dict().items())
    assert ropts["student"].state_dict() == optimizer_before
    assert rsched["student"].state_dict() == scheduler_before
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert restored.data.index == 0


@pytest.mark.parametrize("damage", ["unexpected", "shape", "dtype"])
def test_component_malformed_tensor_precedes_training_state_restore(tmp_path, damage):
    from safetensors.torch import load_file, save_file

    comp, opts, sched = components()
    cycle(comp, opts, sched)
    path = tmp_path / "step"
    checkpoint_io.save_training_components(
        path, components=comp, optimizers=opts, schedulers=sched,
        counters={"student": 1, "fake": 1}, config={})
    state = load_file(str(path / "student.safetensors"))
    if damage == "unexpected":
        state["unexpected.weight"] = torch.zeros(1)
        error = "unexpected model state keys"
    else:
        key = next(iter(state))
        if damage == "shape":
            state[key] = torch.zeros((1, *state[key].shape), dtype=state[key].dtype)
            error = "shape mismatches"
        else:
            dtype = torch.float64 if state[key].dtype == torch.float32 else torch.float32
            state[key] = state[key].to(dtype)
            error = "dtype mismatches"
    save_file(state, str(path / "student.safetensors"))
    manifest = json.loads((path / "components.json").read_text())
    manifest["files"]["student.safetensors"] = (
        path / "student.safetensors").stat().st_size
    (path / "components.json").write_text(json.dumps(manifest))

    restored, ropts, rsched = components()
    before = {name: copy.deepcopy(model.state_dict())
              for name, model in restored.models.items()}
    optimizer_before = copy.deepcopy(ropts["student"].state_dict())
    scheduler_before = copy.deepcopy(rsched["student"].state_dict())
    rng_before = torch.get_rng_state()
    with pytest.raises(ValueError, match=error):
        checkpoint_io.load_training_components(
            path, components=restored, optimizers=ropts, schedulers=rsched)
    for name, model in restored.models.items():
        assert all(torch.equal(value, before[name][key])
                   for key, value in model.state_dict().items())
    assert ropts["student"].state_dict() == optimizer_before
    assert rsched["student"].state_dict() == scheduler_before
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert restored.data.index == 0


def test_named_checkpoint_exactly_resumes_next_update(tmp_path):
    comp, opts, sched = components()
    cycle(comp, opts, sched)
    path = tmp_path / "step1"
    checkpoint_io.save_training_components(path, components=comp, optimizers=opts, schedulers=sched,
                                          counters={"student": 1, "fake": 1}, config={})
    # Rebuild before the resume point so construction cannot disturb restored RNG.
    restored, ropts, rsched = components()
    cycle(comp, opts, sched)
    expected_random = torch.randn(8)
    counters = checkpoint_io.load_training_components(
        path, components=restored, optimizers=ropts, schedulers=rsched)
    assert counters == {"student": 1, "fake": 1}
    assert restored.data.index == 2
    cycle(restored, ropts, rsched)
    assert torch.equal(torch.randn(8), expected_random)
    for name in opts:
        for p, q in zip(comp.models[name].parameters(), restored.models[name].parameters()):
            assert torch.equal(p, q)
        for a, b in zip(opts[name].state.values(), ropts[name].state.values()):
            for key in a:
                assert torch.equal(a[key], b[key])
        assert sched[name].state_dict() == rsched[name].state_dict()
    assert (path / "student.safetensors").is_file()
    assert json.loads((path / "sampling.json").read_text()) == {"steps": 4}
    assert not (path / "teacher.safetensors").exists()
    assert not path.with_name("step1.incomplete").exists()


@pytest.mark.parametrize("damage", ["optimizer", "rng", "identity", "world", "sampling"])
def test_resume_rejects_incomplete_or_incompatible_state(tmp_path, damage):
    comp, opts, sched = components()
    path = tmp_path / "step"
    checkpoint_io.save_training_components(path, components=comp, optimizers=opts, schedulers=sched,
                                          counters={"student": 0, "fake": 0}, config={})
    if damage in ("optimizer", "rng"):
        (path / ("fake_optimizer.pt" if damage == "optimizer" else "rng_state_rank_0.pt")).unlink()
    elif damage == "sampling":
        (path / "sampling.json").write_text('{"steps":3}')
    else:
        manifest = json.loads((path / "components.json").read_text())
        manifest["identity" if damage == "identity" else "world_size"] = {} if damage == "identity" else 2
        (path / "components.json").write_text(json.dumps(manifest))
    def restore():
        checkpoint_io.load_training_components(
            path, components=comp, optimizers=opts, schedulers=sched)

    with pytest.raises(ValueError):
        restore()


def test_schedule_consumes_five_fake_updates_then_student_after_warmup():
    adapter = VGARCMAdapter(cfg=None)
    adapter.cfg = SimpleNamespace(hyperparams=SimpleNamespace(rcm=RCMConfig(tangent_warmup=2)))
    assert [s.name for s in adapter.training_stages({"student": 1})] == ["student"]
    assert [s.name for s in adapter.training_stages({"student": 2})] == ["fake"] * 5 + ["student"]


def test_fresh_run_rejects_existing_metrics(tmp_path):
    from wall_x.trainer.fsdp_trainer.fsdp_trainer import FSDPTrainer

    (tmp_path / "metrics.jsonl").write_text("{}\n")
    trainer = FSDPTrainer.__new__(FSDPTrainer)
    trainer.training_components = object()
    trainer.cfg = SimpleNamespace(checkpoint=SimpleNamespace(save_path=str(tmp_path), resume_from=None))
    with pytest.raises(ValueError, match="choose a new directory"):
        trainer._initialize_training_components()


def test_standard_data_config_does_not_require_internal_provenance(tmp_path, monkeypatch):
    import wall_x.data
    import wall_x.config.loader

    path = tmp_path / "data.yaml"
    path.write_text("dataset: {}\n")
    bundle = object()
    monkeypatch.setattr(wall_x.config.loader, "_build_train_config",
                        lambda *args, **kwargs: SimpleNamespace(model=None))
    monkeypatch.setattr(wall_x.data, "build_data", lambda *args, **kwargs: bundle)
    adapter = VGARCMAdapter(cfg=None)
    adapter.cfg = SimpleNamespace(data=SimpleNamespace(dataset_config_path=str(path)))
    stream = adapter._stream_data(dict(data={}, hyperparams={}, distributed={}), 0, 1)
    assert stream.bundle is bundle
    assert stream.identity["scope"] == "dataset_config"
    assert stream.identity["cursor_replay_exact"] is False


def test_legacy_checkpoint_restores_both_networks_and_data(tmp_path):
    comp, opts, sched = components()
    cycle(comp, opts, sched)
    path = tmp_path / "legacy.pt"
    torch.save(dict(format_version=1, identity=comp.identity, counters={"student": 1, "fake": 1},
                    student=comp.models["student"].state_dict(), fake=comp.models["fake"].state_dict(),
                    optimizers=[opts[n].state_dict() for n in ("student", "fake")],
                    ranks=[dict(rng=checkpoint_io._collect_rng_state(), data=comp.data.state_dict())]), path)
    fresh, fopts, _ = components()
    counters = VGARCMAdapter(cfg=None).load_legacy_training_checkpoint(path, fresh, fopts)
    assert counters == {"student": 1, "fake": 1} and fresh.data.index == 2
    for name in opts:
        for a, b in zip(comp.models[name].parameters(), fresh.models[name].parameters()):
            assert torch.equal(a, b)


def test_legacy_qkv_optimizer_moments_preserve_the_next_update():
    torch.manual_seed(29)
    legacy = torch.nn.ModuleDict({name: torch.nn.Linear(4, 4).double() for name in ("q", "k", "v")})
    packed = torch.nn.ModuleDict({"qkv": torch.nn.Linear(4, 12).double()})
    options = dict(lr=2e-6, betas=(0., .999), weight_decay=.01, foreach=False, fused=False)
    old_opt = torch.optim.AdamW(legacy.parameters(), **options)
    new_opt = torch.optim.AdamW(packed.parameters(), **options)
    for p in legacy.parameters():
        p.grad = torch.randn_like(p)
    old_opt.step()
    weights = legacy.state_dict()
    for kind in ("weight", "bias"):
        getattr(packed["qkv"], kind).data.copy_(torch.cat([weights[f"{n}.{kind}"] for n in ("q", "k", "v")]))
    # Prefixes are present in the real objective; exercise the same name map.
    legacy = torch.nn.Sequential(legacy)
    packed = torch.nn.Sequential(packed)
    saved = VGARCMAdapter._legacy_optimizer_state(old_opt.state_dict(), legacy.state_dict(), packed, new_opt)
    new_opt.load_state_dict(copy.deepcopy(saved))
    for kind in ("weight", "bias"):
        old_grads = [torch.randn_like(getattr(legacy[0][n], kind)) for n in ("q", "k", "v")]
        for name, grad in zip(("q", "k", "v"), old_grads):
            getattr(legacy[0][name], kind).grad = grad
        getattr(packed[0]["qkv"], kind).grad = torch.cat(old_grads)
    old_opt.step()
    new_opt.step()
    for kind in ("weight", "bias"):
        expected = torch.cat([getattr(legacy[0][name], kind) for name in ("q", "k", "v")])
        assert torch.equal(getattr(packed[0]["qkv"], kind), expected)
    old_opt.state[legacy[0]["k"].weight]["step"] += 1
    with pytest.raises(ValueError, match="step differs"):
        VGARCMAdapter._legacy_optimizer_state(old_opt.state_dict(), legacy.state_dict(), packed, new_opt)


@torch.no_grad()
def test_standalone_student_four_steps_and_action_kv_interface(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from tests.vga.rcm.test_objectives import tiny_video, tiny_inputs
    from tests.test_mot_content_memory import fixture
    from wall_x.model.vga.mot.distillation import module
    from wall_x.model.vga.mot.distillation.rcm import rollout
    from wall_x.model.vga.mot.inference import mot_video_denoising_step, mot_action_denoising_step

    net = tiny_video().eval()
    save_file({"net." + k: v for k, v in net.state_dict().items()}, str(tmp_path / "student.safetensors"))
    sampling = dict(method="trigflow", steps=4, sigma_max=80., time_scale=1000., intermediate_angles=[1.5, 1.4, 1.])
    (tmp_path / "sampling.json").write_text(json.dumps(sampling))
    monkeypatch.setattr(module, "_video_model", lambda: tiny_video().eval())
    loaded, params = module.load_student(tmp_path, "cpu")
    batch = module.prepare_batch(tiny_inputs())
    generated = rollout(loaded, batch, RCMConfig())
    assert generated.shape == batch.clean.shape and torch.isfinite(generated).all()
    assert torch.equal(generated[:, :, :1], batch.clean[:, :, :1])
    _, tower, video, action, _, _ = fixture()
    video.update(latents=generated, timestep=torch.zeros(1), context=batch.inputs["context"])
    kv = mot_video_denoising_step(loaded.dit, **video, export_content_keys=True)
    output = mot_action_denoising_step(loaded.dit, tower, video_kv_cache=kv["video_kv_cache"],
                                      video_tokens_per_frame=kv["tokens_per_frame"], action_rope_anchor=10, **action)
    assert output["action_output"].shape == action["action_tokens"].shape
    assert torch.isfinite(output["action_output"]).all()
    assert params == sampling


def raw_config():
    return dict(model_type="wan", task={"dof_config": {"action": 20},
                                       "agent_pos_config": {}, "action_horizon": 128},
                hyperparams={"algorithm": "rcm", "teacher_checkpoint": "/teacher"},
                distributed={"backend": "ddp"}, logging={"enable_validation": False})


def test_rcm_routes_without_changing_standard_model_registration():
    cfg = _build_train_config(raw_config(), source="fixture")
    assert resolve_adapter_class(cfg) is VGARCMAdapter
    assert cfg.hyperparams.rcm.tangent_warmup == 1000
    assert cfg.hyperparams.optimizer.betas == (0., .999)
    for name in ("wan", "uni", "vap"):
        ordinary = SimpleNamespace(model_type=name, hyperparams=SimpleNamespace(algorithm="sl"))
        assert resolve_adapter_class(ordinary) is ADAPTER_REGISTRY[name]


@pytest.mark.parametrize("change", ["unknown", "wrong_model", "fsdp", "accumulation"])
def test_unsupported_recipe_fails_explicitly(change):
    raw = raw_config()
    if change == "unknown":
        raw["hyperparams"]["rcm"] = {"typo": True}
    elif change == "wrong_model":
        raw["model_type"] = "vap"
    elif change == "fsdp":
        raw["distributed"]["backend"] = "fsdp2"
    else:
        raw["hyperparams"]["gradient_accumulation_steps"] = 2
    with pytest.raises(ValueError):
        _build_train_config(raw, source="fixture")
