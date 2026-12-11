import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

from wall_x.data.backends.x2robot_v2.build import (
    _V2DatasetWrapper,
    _resolve_v2_dataset_config,
)


def _load_checkpoint_io():
    try:
        has_safetensors = importlib.util.find_spec("safetensors.torch") is not None
    except ModuleNotFoundError:
        has_safetensors = False

    if "safetensors.torch" not in sys.modules and not has_safetensors:
        safetensors_mod = types.ModuleType("safetensors")
        safetensors_torch_mod = types.ModuleType("safetensors.torch")
        safetensors_torch_mod.load_file = lambda *args, **kwargs: {}
        safetensors_torch_mod.save_file = lambda *args, **kwargs: None
        sys.modules.setdefault("safetensors", safetensors_mod)
        sys.modules["safetensors.torch"] = safetensors_torch_mod

    path = (
        Path(__file__).resolve().parents[1]
        / "wall_x/trainer/fsdp_trainer/checkpoint_io.py"
    )
    spec = importlib.util.spec_from_file_location("_wallx_checkpoint_io", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


checkpoint_io = _load_checkpoint_io()


def test_dataset_bridge_expands_yaml_and_normalizes_include_lists(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("INCLUDE_NAME", "sources.yml")
    monkeypatch.setenv("INVENTORY_NAME", "inventory.yml")
    config = tmp_path / "data.yml"
    config.write_text(
        "dataset:\n"
        "  sources_include: ${INCLUDE_NAME}\n"
        "  streaming:\n"
        "    sources_include: [${INCLUDE_NAME}, other.yml]\n"
        "    inventory_file: ${INVENTORY_NAME}\n"
        "    buffer: {src_root: ${DATA_ROOT}}\n"
    )
    resolved, source = _resolve_v2_dataset_config(
        {"data": {"dataset_config_path": str(config)}}
    )
    expected = [str(tmp_path / name) for name in ("sources.yml", "other.yml")]
    assert source == str(config)
    assert resolved["dataset"]["sources_include"] == expected[:1]
    assert resolved["dataset"]["streaming"]["sources_include"] == expected
    assert resolved["dataset"]["streaming"]["inventory_file"] == str(
        tmp_path / "inventory.yml"
    )
    assert resolved["dataset"]["streaming"]["buffer"]["src_root"] == str(
        tmp_path / "data"
    )


def test_dataset_bridge_does_not_expand_deployment_values_twice(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "literal${UNSET_DATASET_ROOT}"))
    monkeypatch.delenv("UNSET_DATASET_ROOT", raising=False)
    config = tmp_path / "data.yml"
    config.write_text("dataset:\n  sources_include: sources.yml\n  path: ${DATA_ROOT}\n")
    resolved, _ = _resolve_v2_dataset_config({"dataset_config_path": str(config)})
    assert resolved["dataset"]["path"] == str(tmp_path / "literal${UNSET_DATASET_ROOT}")
    assert resolved["dataset"]["sources_include"] == [str(tmp_path / "sources.yml")]


def test_dataset_bridge_rejects_undefined_yaml_variable(tmp_path, monkeypatch):
    monkeypatch.delenv("UNSET_DATASET_ROOT", raising=False)
    config = tmp_path / "data.yml"
    config.write_text("dataset: {sources_include: ${UNSET_DATASET_ROOT}/x.yml}\n")
    with pytest.raises(ValueError, match="UNSET_DATASET_ROOT"):
        _resolve_v2_dataset_config({"dataset_config_path": str(config)})


def test_vga_mot_validator_consumes_the_same_dataset_yaml(tmp_path, monkeypatch):
    from wall_x.trainer.adapters import vga_model_adapter
    from wall_x.trainer.adapters.vga_model_adapter import VGAAdapter

    monkeypatch.setenv("HISTORY_LENGTH", "64")
    config = tmp_path / "data.yml"
    config.write_text(
        "dataset:\n"
        "  window: {history_length: ${HISTORY_LENGTH}, history_interval: 8,\n"
        "           params: {history_units: raw, pin_episode_first_frame: false}}\n"
        "  processors: {epilogue: {params: {prepend_episode_first_frame: false}}}\n"
    )
    adapter = VGAAdapter(cfg=None)
    adapter.cfg = types.SimpleNamespace(
        data=types.SimpleNamespace(dataset_config_path=str(config)),
        task=types.SimpleNamespace(dof_config={"action": 20}, agent_pos_config={}),
    )
    captured = {}

    def capture(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(
        vga_model_adapter, "validate_mot_epilogue_matches_model", capture,
        raising=False,
    )
    import wall_x.model.vga.mot.action_chunk_geometry as geometry

    monkeypatch.setattr(geometry, "validate_mot_epilogue_matches_model", capture)
    monkeypatch.setattr(geometry, "validate_mot_window_action_horizon", lambda **_: None)
    monkeypatch.setattr(geometry, "validate_mot_action_layout_dims", lambda **_: None)
    model = types.SimpleNamespace(
        mot_rolling_context=True,
        mot_history_clip=False,
        mot_num_history_frames=64,
        mot_action_chunk_size=8,
        mot_event_zero_rope=False,
        mot_history_stride=8,
        mot_video_rope_stride=8,
        mot_action_horizon=128,
        action_dim=20,
        mot_proprio_dim=20,
        mot_action_target_space="chunk_relative",
    )
    adapter._validate_mot_dataset_config(model)
    assert captured["dataset_cfg"]["dataset"]["window"] == {
        "history_length": 64,
        "history_interval": 8,
        "params": {"history_units": "raw", "pin_episode_first_frame": False},
    }


def test_vga_v2_adapter_forwards_complete_resume_state(monkeypatch):
    import wall_x.data
    from wall_x.trainer.adapters.vga_model_adapter import VGAAdapter

    adapter = VGAAdapter(cfg=None)
    adapter.cfg = types.SimpleNamespace(data=types.SimpleNamespace(dataset_type="x2robot_v2"))
    captured = {}

    def capture(cfg, ctx):
        captured["resume_state"] = ctx.resume_state
        return types.SimpleNamespace(dataset=object(), train_loader=object(), train_iters=10)

    monkeypatch.setattr(wall_x.data, "build_data", capture)
    normalizer_action = {"action": [1]}
    normalizer_propri = {"propri": [2]}
    dataset_state = {"backend": "x2robot_v2", "format_version": 1}
    indices = {"is_incomplete_epoch": True}
    adapter.load_dataset(
        None,
        None,
        0,
        1,
        model_config=types.SimpleNamespace(mot_enabled=False),
        normalizer_action=normalizer_action,
        normalizer_propri=normalizer_propri,
        dataset_state=dataset_state,
        sampler_state_path="checkpoint/sampler_state_rank_0.pt",
        resume_indices=indices,
        training_checkpoint="checkpoint/streaming",
    )

    assert captured["resume_state"] == {
        "indices": indices,
        "sampler_state_path": "checkpoint/sampler_state_rank_0.pt",
        "dataset_state": dataset_state,
        "training_checkpoint": "checkpoint/streaming",
    }


def test_streaming_resume_handoff_requires_opt_in_and_commit(tmp_path):
    assert checkpoint_io.resolve_streaming_checkpoint_path(
        checkpoint_path=str(tmp_path), restore_dataset_state=True, world_size=1
    ) is None
    streaming = tmp_path / "streaming"
    streaming.mkdir()
    with pytest.raises(ValueError, match="manifest is missing"):
        checkpoint_io.resolve_streaming_checkpoint_path(
            checkpoint_path=str(tmp_path), restore_dataset_state=True, world_size=1
        )
    (streaming / "manifest.json").write_text("{}")
    assert checkpoint_io.resolve_streaming_checkpoint_path(
        checkpoint_path=str(tmp_path), restore_dataset_state=False, world_size=1
    ) is None
    with pytest.raises(ValueError, match="not fully published"):
        checkpoint_io.resolve_streaming_checkpoint_path(
            checkpoint_path=str(tmp_path), restore_dataset_state=True, world_size=1
        )
    from tests.streaming_fixtures import committed_training_checkpoint
    valid = tmp_path / "valid"
    committed_training_checkpoint(valid)
    assert checkpoint_io.resolve_streaming_checkpoint_path(
        checkpoint_path=str(valid), restore_dataset_state=True, world_size=1
    ) == str(valid / "streaming")
    assert checkpoint_io.resolve_streaming_checkpoint_path(
        checkpoint_path=str(valid), restore_dataset_state=True, world_size=8
    ) == str(valid / "streaming")


@pytest.mark.parametrize("restore", [False, True])
def test_vap_and_uni_adapters_forward_exact_streaming_handoff(monkeypatch, restore):
    import wall_x.data
    from wall_x.trainer.adapters.pi0_model_adapter import PI0Adapter
    from wall_x.trainer.adapters.vla_model_adapter import VLAdapter

    for adapter_cls, model_type in ((PI0Adapter, "pi0"), (VLAdapter, "uni")):
        adapter = adapter_cls(cfg=None, model_type=model_type)
        adapter.cfg = types.SimpleNamespace(
            data=types.SimpleNamespace(dataset_type="x2robot_v2"),
            checkpoint=types.SimpleNamespace(resume_from="checkpoint"),
        )
        captured = {}

        def capture(cfg, ctx):
            captured["resume_state"] = ctx.resume_state
            return types.SimpleNamespace(
                dataset=object(), train_loader=object(), train_iters=10)

        monkeypatch.setattr(wall_x.data, "build_data", capture)
        adapter.load_dataset(
            None, None, 0, 1,
            training_checkpoint="checkpoint/streaming" if restore else None,
        )
        expected = "checkpoint/streaming" if restore else None
        if not restore:
            assert captured["resume_state"] is None
            continue
        resume_state = captured["resume_state"]
        assert resume_state is not None
        assert resume_state["indices"] is None
        assert resume_state["dataset_state"] is None
        assert resume_state["training_checkpoint"] == expected


class _FakeSampler:
    batch_size = 2

    def __init__(self):
        self.epoch = 0
        self.consumed = 0

    def set_epoch(self, epoch):
        if epoch != self.epoch:
            self.epoch = epoch
            self.consumed = 0

    def advance(self, n):
        self.consumed += n

    def state_dict(self):
        return {"seed": 7, "epoch": self.epoch, "consumed": self.consumed}

    def load_state_dict(self, state):
        self.epoch = state["epoch"]
        self.consumed = state["consumed"]


def test_v2_wrapper_round_trips_sampler_state():
    sampler = _FakeSampler()
    wrapper = _V2DatasetWrapper(
        object(),
        train_dataloader=None,
        train_num=10,
        train_sampler=sampler,
    )

    wrapper.set_epoch(3)
    wrapper.advance(6)
    state = wrapper.dataset_state_dict()

    restored_sampler = _FakeSampler()
    restored = _V2DatasetWrapper(
        object(),
        train_dataloader=None,
        train_num=10,
        train_sampler=restored_sampler,
    )
    restored.load_dataset_state_dict(state)
    restored.set_epoch(3)

    assert restored_sampler.epoch == 3
    assert restored_sampler.consumed == 6


def test_v2_wrapper_skips_sampler_state_on_world_size_mismatch():
    sampler = _FakeSampler()
    wrapper = _V2DatasetWrapper(
        object(),
        train_dataloader=None,
        train_num=10,
        train_sampler=sampler,
    )

    wrapper.load_dataset_state_dict(
        {
            "backend": "x2robot_v2",
            "format_version": 1,
            "rank": 0,
            "world_size": 2,
            "train_sampler": {"seed": 7, "epoch": 3, "consumed": 6},
        }
    )

    assert sampler.epoch == 0
    assert sampler.consumed == 0


def test_v2_wrapper_skips_sampler_state_on_rank_mismatch():
    sampler = _FakeSampler()
    wrapper = _V2DatasetWrapper(
        object(),
        train_dataloader=None,
        train_num=10,
        train_sampler=sampler,
    )

    wrapper.load_dataset_state_dict(
        {
            "backend": "x2robot_v2",
            "format_version": 1,
            "rank": 1,
            "world_size": 1,
            "train_sampler": {"seed": 7, "epoch": 3, "consumed": 6},
        }
    )

    assert sampler.epoch == 0
    assert sampler.consumed == 0


def test_checkpoint_io_saves_and_loads_dataset_state(tmp_path):
    sampler = _FakeSampler()
    wrapper = _V2DatasetWrapper(
        object(),
        train_dataloader=None,
        train_num=10,
        train_sampler=sampler,
    )
    wrapper.advance(4)

    checkpoint_io._save_dataset_state(
        ckpt_path=str(tmp_path),
        dataset=wrapper,
        rank=0,
        log_fn=lambda *args, **kwargs: None,
    )

    loaded = checkpoint_io.load_dataset_state(
        checkpoint_path=str(tmp_path),
        rank=0,
        current_world_size=1,
        log_fn=lambda *args, **kwargs: None,
    )

    assert loaded["backend"] == "x2robot_v2"
    assert loaded["train_sampler"]["consumed"] == 4


def test_checkpoint_io_skips_dataset_state_on_world_size_mismatch(tmp_path):
    state = {
        "backend": "x2robot_v2",
        "format_version": 1,
        "rank": 0,
        "world_size": 2,
        "train_sampler": {"seed": 7, "epoch": 0, "consumed": 4},
    }
    torch.save(state, tmp_path / "dataset_state_rank_0.pt")

    loaded = checkpoint_io.load_dataset_state(
        checkpoint_path=str(tmp_path),
        rank=0,
        current_world_size=1,
        log_fn=lambda *args, **kwargs: None,
    )

    assert loaded is None
