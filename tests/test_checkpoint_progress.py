"""CPU regression for periodic/final/epoch checkpoint progress and legacy reads."""
import ast
import contextlib
from types import SimpleNamespace
from pathlib import Path

import pytest
from unittest import mock
import torch

from wall_x.trainer.fsdp_trainer import checkpoint_io
from wall_x.trainer.fsdp_trainer.progress import load_progress
from x2robot_dataset_v2.streaming.checkpoint_io import (
    MANIFEST, TRAINING_COMPLETE)
from tests.streaming_fixtures import committed_training_checkpoint


def save_metadata(path, step, complete=None):
    path.mkdir(exist_ok=True)
    checkpoint_io._save_training_checkpoint_metadata(
        ckpt_path=str(path), config={}, epoch=3, global_step=step,
        epoch_complete=complete, seed=42, world_size=1,
        normalizer_action=None, normalizer_propri=None, log_fn=lambda *a: None)


def components():
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1 / (s + 1))
    return model, optimizer, scheduler


@pytest.mark.parametrize("restore,world_size", [(False, 1), (True, 1), (True, 8)])
def test_trainer_streaming_handoff_respects_restore(
    tmp_path, monkeypatch, restore, world_size
):
    from wall_x.trainer.fsdp_trainer import fsdp_trainer

    committed_training_checkpoint(tmp_path)
    streaming = tmp_path / "streaming"
    trainer = fsdp_trainer.FSDPTrainer.__new__(fsdp_trainer.FSDPTrainer)
    trainer.cfg = SimpleNamespace(
        checkpoint=SimpleNamespace(
            resume_from=str(tmp_path), restore_dataset_state=restore),
        hyperparams=SimpleNamespace(batch_size_per_gpu=1),
        data=SimpleNamespace(batch_size=None),
    )
    trainer.rank = 0
    trainer.world_size = world_size
    trainer.global_step = 0
    trainer.model_config = trainer.tokenizer_mixin = None
    trainer.train_action_tokenizer = trainer.val_action_tokenizer = None
    trainer.normalizer_action = trainer.normalizer_propri = None
    trainer.processor = trainer.data_config = None
    trainer.log = lambda *args, **kwargs: None
    trainer._prepare_train_iter_display = lambda *args: None
    trainer._restore_streaming_after_dataset = mock.Mock()
    captured = {}

    class Adapter:
        def load_step_and_epoch(self, path, incomplete):
            return {"global_step": 0, "next_global_step": 0, "start_epoch": 0}

        def load_dataset(self, *args, **kwargs):
            captured.update(kwargs)
            return object(), [object()], 1

    trainer.adapter = Adapter()
    monkeypatch.setattr(fsdp_trainer.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(fsdp_trainer, "barrier", lambda: None)
    monkeypatch.setattr(fsdp_trainer, "all_gather_object", lambda value: [value])
    trainer.load_dataset()
    trainer._restore_streaming_after_dataset.assert_called_once_with()
    expected = str(streaming) if restore else None
    assert captured.get("training_checkpoint") == expected


def test_fresh_streaming_run_does_not_require_training_payload():
    from wall_x.trainer.fsdp_trainer import fsdp_trainer

    trainer = fsdp_trainer.FSDPTrainer.__new__(fsdp_trainer.FSDPTrainer)
    trainer._resume_checkpoint_path = None
    trainer.cfg = SimpleNamespace(
        checkpoint=SimpleNamespace(restore_dataset_state=False))
    trainer.train_dataloader = mock.Mock()

    trainer._restore_streaming_after_dataset()

    trainer.train_dataloader.restore_training_checkpoint.assert_not_called()


def test_streaming_resume_without_dataset_restore_skips_payload():
    from wall_x.trainer.fsdp_trainer import fsdp_trainer

    trainer = fsdp_trainer.FSDPTrainer.__new__(fsdp_trainer.FSDPTrainer)
    trainer._resume_checkpoint_path = "/tmp/checkpoint"
    trainer.cfg = SimpleNamespace(
        checkpoint=SimpleNamespace(restore_dataset_state=False))
    trainer.train_dataloader = mock.Mock()

    trainer._restore_streaming_after_dataset()

    trainer.train_dataloader.restore_training_checkpoint.assert_not_called()


def test_missing_training_commit_is_rejected_before_trainer_handoff(tmp_path):
    streaming = tmp_path / "streaming"
    streaming.mkdir()
    (streaming / MANIFEST).write_text("{}")
    with pytest.raises(ValueError, match="not fully published"):
        checkpoint_io.preflight_streaming_checkpoint_restore(
            checkpoint_path=str(tmp_path), restore_dataset_state=True, world_size=1)


class _CaptureLoader:
    def __init__(self, num_workers=0):
        self._checkpoint_timeout_s = 2
        self.dataset = SimpleNamespace(scheduler_service=SimpleNamespace(
            _checkpoint_quiesce=object()))
        self.captured = None
        self.resumed = 0
        self.num_workers = num_workers
        self.conveyor = SimpleNamespace(num_workers=max(1, num_workers))

    def capture_training_checkpoint_for_save(self, directory, *, world_size, rank=None, timeout_s):
        self.capture_world_size = world_size
        self.capture_rank = rank
        self.captured = directory
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory() as temporary:
            committed_training_checkpoint(Path(temporary))
            shutil.copytree(str(Path(temporary) / "streaming"), directory)
        return str(Path(directory) / MANIFEST)

    def _checkpoint_dataset_identity(self):
        return "test-manifest|anchors=frame"

    def validate_training_checkpoint(self, *, training_checkpoint):
        from x2robot_dataset_v2.streaming.checkpoint_io import (
            load_streaming_training_checkpoint)
        _, payload = load_streaming_training_checkpoint(
            training_checkpoint, dataset_identity=self._checkpoint_dataset_identity())
        if payload["conveyor"]["num_workers"] != max(1, self.num_workers):
            raise ValueError("Conveyor checkpoint worker count is incompatible")

    def resume_training_checkpoint_after_save(self):
        self.resumed += 1


def _trainer_for_save(tmp_path, monkeypatch, loader):
    from wall_x.trainer.fsdp_trainer import fsdp_trainer

    monkeypatch.setattr(fsdp_trainer, "is_main_process", lambda: True)
    model, optimizer, scheduler = components()
    trainer = fsdp_trainer.FSDPTrainer.__new__(fsdp_trainer.FSDPTrainer)
    trainer.training_components = None
    trainer._wait_frozen_prefetch = lambda: None
    trainer.cfg = SimpleNamespace(checkpoint=SimpleNamespace(
        save_path=str(tmp_path), keep_last=0))
    trainer.dataset = SimpleNamespace(
        get_train_dataloader=lambda: loader, dataset_state_dict=lambda: {"cursor": 1})
    trainer.train_dataloader = loader
    trainer.rank = trainer.global_step = 0
    trainer.world_size = 1
    trainer.model, trainer.optimizer, trainer.lr_scheduler = model, optimizer, scheduler
    trainer._checkpoint_config_dict = lambda: {}
    trainer.seed, trainer.seed_across_ranks = 17, "same"
    trainer.normalizer_action = trainer.normalizer_propri = trainer.grad_scaler = None
    trainer._frozen_prefixes = trainer.ema_shadow = None
    trainer.log = lambda *args: None
    return trainer


def test_real_trainer_staged_save_commits_every_file(tmp_path, monkeypatch):
    from x2robot_dataset_v2.streaming.checkpoint_io import (
        verify_training_checkpoint_complete)

    loader = _CaptureLoader()
    trainer = _trainer_for_save(tmp_path, monkeypatch, loader)
    trainer.save_checkpoint(3, 1)
    path = tmp_path / "3_1"
    verify_training_checkpoint_complete(str(path))
    assert not Path(str(path) + ".incomplete").exists()
    assert loader.captured.endswith(".incomplete/streaming")
    assert loader.resumed == 1


@pytest.mark.parametrize("failure", ["model", "publish", "rename"])
def test_trainer_save_failure_preserves_staging_and_releases_capture(
        tmp_path, monkeypatch, failure):
    loader = _CaptureLoader()
    trainer = _trainer_for_save(tmp_path, monkeypatch, loader)

    def reject(*args, **kwargs):
        raise OSError(f"Injected {failure} failure")

    if failure == "model":
        monkeypatch.setattr(checkpoint_io, "_save_ddp_state_dict", reject)
    elif failure == "publish":
        monkeypatch.setattr(checkpoint_io, "_publish_streaming_checkpoint", reject)
    else:
        original_replace = checkpoint_io.os.replace

        def reject_checkpoint_rename(source, destination):
            if str(destination) == str(tmp_path / "3_1"):
                raise OSError("Injected checkpoint rename failure")
            return original_replace(source, destination)

        monkeypatch.setattr(checkpoint_io.os, "replace", reject_checkpoint_rename)
    with pytest.raises(OSError, match="Injected"):
        trainer.save_checkpoint(3, 1)
    assert loader.resumed == 1
    assert not (tmp_path / "3_1").exists()
    assert (tmp_path / "3_1.incomplete").is_dir()
    assert not (tmp_path / "3_1.incomplete" / TRAINING_COMPLETE).exists()


def test_trainer_save_distributed_exact_capture_commits_once(tmp_path, monkeypatch):
    from x2robot_dataset_v2.streaming.checkpoint_io import (
        verify_training_checkpoint_complete)

    loader = _CaptureLoader()
    trainer = _trainer_for_save(tmp_path, monkeypatch, loader)
    trainer.world_size = 8
    trainer.rank = 0
    barriers = []
    monkeypatch.setattr(
        torch.distributed, "barrier", lambda *args, **kwargs: barriers.append(1))
    monkeypatch.setattr(checkpoint_io.dist, "is_available", lambda: False)
    trainer.save_checkpoint(3, 1)
    verify_training_checkpoint_complete(str(tmp_path / "3_1"))
    assert (loader.capture_world_size, loader.capture_rank) == (8, 0)
    assert loader.resumed == 1
    assert len(barriers) >= 3


@pytest.mark.parametrize("rank", [0, 3])
def test_streaming_capture_dispatches_rank_and_releases_in_order(
        tmp_path, monkeypatch, rank):
    events = []
    calls = []

    class Loader:
        conveyor = SimpleNamespace(
            pause=SimpleNamespace(is_set=lambda: False))

        def capture_training_checkpoint_for_save(
                self, directory, *, world_size, rank, timeout_s):
            calls.append((world_size, rank, directory))
            return str(Path(directory) / MANIFEST)

        def resume_training_checkpoint_after_save(self):
            events.append("resume")

    monkeypatch.setattr(
        torch.distributed, "barrier", lambda *args, **kwargs: events.append("barrier"))
    with checkpoint_io.streaming_checkpoint_for_save(
            loader=Loader(), directory=str(tmp_path / "streaming"),
            world_size=8, rank=rank, timeout_s=1):
        events.append("body")
    assert calls == [(8, rank, str(tmp_path / "streaming"))]
    if rank == 0:
        assert events == ["body", "barrier", "resume", "barrier"]
    else:
        assert events == ["body", "barrier", "barrier", "resume"]



    (tmp_path / "model.safetensors").touch()
    restored = {"block.weight": torch.tensor([1.0])}
    reads = []
    calls = []

    monkeypatch.setattr(checkpoint_io.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(checkpoint_io.dist, "get_rank", lambda: 3)
    monkeypatch.setattr(
        checkpoint_io, "load_file",
        lambda path: reads.append(path) or restored.copy(),
    )
    monkeypatch.setattr(
        checkpoint_io, "_without_pi0_joint_layer_alias_modules",
        lambda model: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        checkpoint_io, "set_model_state_dict",
        lambda model, model_state_dict, options: calls.append(
            (model_state_dict, options)
        ),
    )

    checkpoint_io._load_fsdp2_or_dmuon_full(
        checkpoint_path=str(tmp_path),
        model=torch.nn.Module(),
        optimizer=None,
        lr_scheduler=None,
        is_dmuon=False,
        ws_mismatch=False,
        ema_shadow=None,
        require_optimizer_state=False,
        require_scheduler_state=False,
        require_ema_state=False,
        log_fn=lambda *args: None,
    )

    assert reads == [str(tmp_path / "model.safetensors")]
    assert calls[0][0] == restored
    assert calls[0][1].full_state_dict is True
    assert calls[0][1].cpu_offload is True
    assert calls[0][1].broadcast_from_rank0 is False


def test_required_dmuon_resume_rejects_missing_optimizer_fqn(monkeypatch):
    from dmuon import checkpoint as dmuon_checkpoint

    dp = object()
    optimizer = SimpleNamespace(
        state={},
        _dp_to_muon_group_idx={id(dp): 0},
        _dp_to_adamw_group_idx={},
    )
    model = SimpleNamespace(named_parameters=lambda: [])
    monkeypatch.setattr(
        dmuon_checkpoint, "_compute_dedicated_fqns", lambda model: {dp: "weight"}
    )
    monkeypatch.setattr(checkpoint_io.dist, "is_initialized", lambda: False)

    with pytest.raises(RuntimeError, match="Required DMuon optimizer resume"):
        checkpoint_io._log_dmuon_optimizer_resume_diagnostics(
            model=model,
            optimizer=optimizer,
            optim_sd={"dedicated": {}, "dedicated_adamw": {}, "fsdp": {}},
            required=True,
            log_fn=lambda *args: None,
        )


def update(model, optimizer, scheduler):
    optimizer.zero_grad()
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    scheduler.step()


@pytest.mark.parametrize("kind", ["periodic", "final", "epoch"])
def test_new_checkpoint_restores_exact_next_update_and_lr(tmp_path, kind):
    model, optimizer, scheduler = components()
    for _ in range(21):
        update(model, optimizer, scheduler)
    save_metadata(tmp_path, 21, kind == "epoch")
    torch.save(optimizer.state_dict(), tmp_path / "optimizer.pt")
    torch.save(scheduler.state_dict(), tmp_path / "scheduler.pt")
    state = load_progress(str(tmp_path), False)
    assert state == dict(global_step=21, next_global_step=21,
                         start_epoch=4 if kind == "epoch" else 3)
    clone, restored, schedule2 = components()
    clone.load_state_dict(model.state_dict())
    checkpoint_io._resume_ddp_optimizer_scheduler(
        checkpoint_path=str(tmp_path), optimizer=restored, lr_scheduler=schedule2,
        require_optimizer_state=True, require_scheduler_state=True, log_fn=lambda *a: None)
    assert schedule2.last_epoch == state["next_global_step"] == 21
    assert restored.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
    for _ in range(state["next_global_step"], 31):
        update(clone, restored, schedule2)
        update(model, optimizer, scheduler)
    assert schedule2.last_epoch == 31
    for left, right in zip(model.parameters(), clone.parameters()):
        torch.testing.assert_close(left, right)
        assert restored.state[right]["step"].item() == 31


@pytest.mark.parametrize("raw,count", [(20, 21), (21, 21), (30000, 30001)])
def test_legacy_periodic_and_final_use_scheduler_counter(tmp_path, raw, count):
    path = tmp_path / f"3_{raw}"
    save_metadata(path, raw)
    torch.save({"last_epoch": count}, path / "scheduler.pt")
    state = load_progress(str(path), False)
    assert state["next_global_step"] == count
    assert state["start_epoch"] == 3  # no dataset cursor does not imply epoch end


def test_legacy_already_affected_resume_repaired_with_warning(tmp_path):
    save_metadata(tmp_path, 31)
    torch.save({"last_epoch": 30}, tmp_path / "scheduler.pt")
    with pytest.warns(RuntimeWarning, match="off-by-one"):
        assert load_progress(str(tmp_path), False)["next_global_step"] == 30


def test_legacy_epoch_only_save_advances_epoch(tmp_path):
    path = tmp_path / "3"
    save_metadata(path, 21)
    torch.save({"last_epoch": 21}, path / "scheduler.pt")
    assert load_progress(str(path), False)["start_epoch"] == 4
    assert load_progress(str(path), True)["start_epoch"] == 3


def test_ambiguous_legacy_count_refused(tmp_path):
    save_metadata(tmp_path, 100)
    torch.save({"last_epoch": 21}, tmp_path / "scheduler.pt")
    with pytest.raises(ValueError, match="Ambiguous"):
        load_progress(str(tmp_path), False)


def test_versioned_counters_not_silently_reinterpreted(tmp_path):
    save_metadata(tmp_path, 21, False)
    state = torch.load(tmp_path / "global_step.pth", weights_only=True)
    state["next_global_step"] = 22
    torch.save(state, tmp_path / "global_step.pth")
    with pytest.raises(ValueError, match="Inconsistent"):
        load_progress(str(tmp_path), False)


def test_actual_loop_increments_once_before_periodic_save():
    # Pin the caller ordering responsible for the real-world bug, in addition
    # to the optimizer round-trip tests. No model/CUDA construction is needed.
    source = Path(__file__).resolve().parents[1] / "wall_x/trainer/fsdp_trainer/fsdp_trainer.py"
    tree = ast.parse(source.read_text())
    loop = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "train_loop")
    increments = [n for n in ast.walk(loop) if isinstance(n, ast.AugAssign)
                  and ast.unparse(n.target) == "self.global_step"]
    saves = [n for n in ast.walk(loop) if isinstance(n, ast.Call)
             and ast.unparse(n.func) == "self.save_checkpoint"]
    assert len(increments) == 1 and len(saves) == 1
    assert increments[0].lineno < saves[0].lineno
    assert ast.unparse(increments[0].value) == "1"


def test_production_update_save_block_counts_periodic_and_final(tmp_path):
    # Execute the actual post-update block with a CPU fixture. This checks the
    # boundary ordering rather than reimplementing the trainer's increment.
    source = Path(__file__).resolve().parents[1] / "wall_x/trainer/fsdp_trainer/fsdp_trainer.py"
    tree = ast.parse(source.read_text())
    loop = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "train_loop")
    block = next(n.body for n in ast.walk(loop) if isinstance(n, ast.If)
                 and any(isinstance(s, ast.AugAssign) and ast.unparse(s.target) == "self.global_step" for s in n.body))
    start = next(i for i, n in enumerate(block) if isinstance(n, ast.Expr)
                 and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == "self._advance_dataset")
    end = next(i for i, n in enumerate(block) if isinstance(n, ast.If)
               and ast.unparse(n.test) == "self._should_visualize()") + 1
    code = compile(ast.Module(body=block[start:end], type_ignores=[]), str(source), "exec")
    saved = []
    trainer = SimpleNamespace(global_step=0, micro_step=0, _checkpoint_epoch_complete=False,
                              _advance_dataset=lambda n: None,
                              _should_validate=lambda: False, _should_visualize=lambda: False)
    trainer._should_save_checkpoint = lambda: trainer.global_step % 20 == 0
    def save(epoch, step):
        path = tmp_path / f"{epoch}_{step}"
        save_metadata(path, trainer.global_step, trainer._checkpoint_epoch_complete)
        saved.append(path)
    trainer.save_checkpoint = save
    env = dict(self=trainer, epoch=3, pending_dataset_samples=1, i=0,
               stop_step=100, total=100, _infinite_loader=True,
               time=__import__("time"), zone=lambda _: contextlib.nullcontext(),
               Z=SimpleNamespace(SAVE_CHECKPOINT=0), is_main_process=lambda: False)
    for _ in range(21):
        exec(code, env)
    save(3, trainer.global_step)  # same API used by BaseTrainer.fit final save
    assert [p.name for p in saved] == ["3_20", "3_21"]
    assert [load_progress(str(p), False)["next_global_step"] for p in saved] == [20, 21]


def test_versioned_scheduler_mismatch_refused(tmp_path):
    save_metadata(tmp_path, 21, False)
    torch.save({"last_epoch": 20}, tmp_path / "scheduler.pt")
    with pytest.raises(ValueError, match="scheduler counter"):
        load_progress(str(tmp_path), False)


def test_dmuon_checkpoint_strips_torch_compile_orig_mod_keys(tmp_path, monkeypatch):
    import copy

    import dmuon
    from safetensors.torch import load_file

    model, optimizer, scheduler = components()
    model_sd = {
        "core.blocks.0._orig_mod.weight": torch.ones(1),
        "vae._orig_mod.weight": torch.ones(1),
    }
    optim_sd = {
        "fsdp": {"core.blocks.0._orig_mod.weight": {"exp_avg": torch.ones(1)}},
        "dedicated": {
            "core.blocks.0._orig_mod.weight": {"momentum_buffer": torch.ones(1)}
        },
        "dedicated_adamw": {},
        "param_groups": [],
    }
    monkeypatch.setattr(dmuon, "get_model_state_dict", lambda *a, **k: dict(model_sd))
    monkeypatch.setattr(
        dmuon, "get_optimizer_state_dict", lambda *a, **k: copy.deepcopy(optim_sd)
    )
    checkpoint_io._save_dmuon_state_dict(
        ckpt_path=str(tmp_path), model=model, optimizer=optimizer,
        lr_scheduler=scheduler, is_main=True, log_fn=lambda *a, **k: None,
    )
    saved = load_file(str(tmp_path / "model.safetensors"))
    assert set(saved) == {"core.blocks.0.weight", "vae.weight"}
    saved_optim = torch.load(tmp_path / "optimizer.pt", weights_only=False)
    assert set(saved_optim["fsdp"]) == {"core.blocks.0.weight"}
    assert set(saved_optim["dedicated"]) == {"core.blocks.0.weight"}

    from wall_x.trainer.fsdp_trainer import checkpoint_io as ckpt_io

    assert ckpt_io._strip_compiled_orig_mod_keys(
        {"a._orig_mod.b": 1, "c": 2}) == {"a.b": 1, "c": 2}
    with pytest.raises(ValueError, match="Duplicate checkpoint key"):
        ckpt_io._strip_compiled_orig_mod_keys(
            {"a._orig_mod.b": 1, "a.b": 2})
