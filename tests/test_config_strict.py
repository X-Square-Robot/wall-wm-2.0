"""Fail-closed typed YAML validation and its explicit migration path."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pytest
import yaml

from wall_x.config.cli import main as wallx_main
from wall_x.config.loader import (
    ConfigValidationError,
    _build_dataclass,
    _build_train_config,
    dump_config,
    load_config,
    load_train_config_from_checkpoint,
    save_config,
)
from wall_x.data._registry import _reset_data_backend


REPO = Path(__file__).resolve().parents[1]


def _raw_config():
    return {
        "model_type": "wan",
        "task": {
            "dof_config": {"action": 1},
            "agent_pos_config": {"state": 1},
            "action_horizon": 1,
        },
    }


def test_unknown_fields_are_aggregated_with_paths_and_suggestions():
    raw = _raw_config() | {
        "unknown_top": True,
        "model": {"mot_hisotry_compact": True},
        "debug": {"module_metric": True},
        "distributed": {"fsdp": {"reduce_dype": "bf16"}},
    }
    with pytest.raises(ConfigValidationError) as caught:
        _build_train_config(raw, source="<strict-test>")
    message = str(caught.value)
    assert "unknown_top" in message
    assert "model.mot_hisotry_compact" in message
    assert "debug.module_metric" in message
    assert "did you mean 'debug.module_metrics'" in message
    assert "distributed.fsdp.reduce_dype" in message
    assert "did you mean 'distributed.fsdp.reduce_dtype'" in message


def test_optimizer_and_scheduler_use_their_selected_schemas():
    raw = _raw_config()
    raw["hyperparams"] = {
        "optimizer": {"optimizer_type": "adamw", "learning_rat": 1e-4},
        "scheduler": {"scheduler_type": "cosine", "warmup_steps": 2},
    }
    with pytest.raises(ConfigValidationError) as caught:
        _build_train_config(raw, source="<nested-test>")
    message = str(caught.value)
    assert "hyperparams.optimizer.learning_rat" in message
    assert "hyperparams.scheduler.warmup_steps" in message


def test_warn_is_an_explicit_non_silent_migration_mode():
    raw = _raw_config()
    raw["debug"] = {"module_metric": True}
    with pytest.warns(UserWarning, match="debug.module_metric"):
        cfg = _build_train_config(
            raw, source="<migration-test>", unknown_fields="warn"
        )
    assert cfg.debug.module_metrics is False
    with pytest.raises(ValueError, match="unknown_fields"):
        _build_train_config(raw, source="<bad-policy>", unknown_fields="ignore")


def test_extra_fields_require_a_class_local_opt_in():
    @dataclass
    class Closed:
        known: int = 1

    @dataclass
    class Open:
        __config_allow_extra__ = True
        known: int = 1

    with pytest.raises(ConfigValidationError, match="extension"):
        _build_dataclass(Closed, {"extension": 2})
    assert _build_dataclass(Open, {"extension": 2}).known == 1


def test_distributed_aliases_are_normalized_before_strict_validation():
    raw = _raw_config()
    raw["distributed"] = {"use_fsdp": True}
    with pytest.warns(FutureWarning, match="config deprecation"):
        cfg = _build_train_config(raw, source="<alias-test>")
    assert cfg.distributed.backend == "fsdp2"


def test_data_aliases_are_normalized_and_conflicts_fail():
    raw = _raw_config()
    raw["data"] = {
        "dataset_type": "x2robot_v1",
        "enable_cfg_ratio": False,
        "filter_scene_change": True,
        "cfg_low_frame_threshold": 121,
        "cfg_upper_frame_limit": 300,
    }
    with pytest.warns(FutureWarning, match="config deprecation"):
        cfg = _build_train_config(raw, source="<data-alias-test>")
    assert cfg.data.enable_cfg is False
    assert cfg.data.remove_scene_changes is True
    assert cfg.data.cfg_min_frame_threshold == 121
    assert cfg.data.cfg_max_frame_threshold == 300
    assert cfg._raw_data["enable_cfg_ratio"] is False

    raw["data"]["enable_cfg"] = True
    with pytest.raises(ValueError, match="data.enable_cfg_ratio conflicts"):
        _build_train_config(raw, source="<data-alias-conflict>")


def test_checkpoint_snapshot_and_serving_gate_fields_are_typed():
    raw = _raw_config()
    raw["data"] = {
        "dataset_type": "x2robot_v2",
        "dataset_config_effective": {"dataset": {"dataset_type": "streaming"}},
    }
    raw["serving"] = {"data": {"trainer_pi0_model_hash": "abc123"}}
    cfg = _build_train_config(raw, source="<checkpoint-fields-test>")
    assert cfg.data.dataset_config_effective["dataset"]["dataset_type"] == "streaming"
    assert cfg.serving.data.trainer_pi0_model_hash == "abc123"


def test_config_version_and_checkpoint_roundtrip(tmp_path):
    cfg = _build_train_config(_raw_config(), source="<roundtrip-test>")
    dumped = dump_config(cfg)
    assert dumped["config_version"] == 1
    save_config(cfg, str(tmp_path))
    _reset_data_backend()
    restored = load_train_config_from_checkpoint(str(tmp_path))
    assert restored.config_version == 1
    with pytest.raises(ValueError, match="Unsupported config_version"):
        _build_train_config(
            _raw_config() | {"config_version": 999}, source="<future-test>"
        )


def test_vga_config_weight_io_does_not_silently_filter_fields(tmp_path):
    from wall_x.model.vga.config_weight_io import VGAConfigWeightIO

    path = tmp_path / "model.yaml"
    path.write_text("mot_history_compact: true\nmot_hisotry_clip: true\n")
    with pytest.raises(ConfigValidationError, match="model.mot_hisotry_clip"):
        VGAConfigWeightIO().load_model_config(str(path))


def test_wallx_config_validate_success_and_failure(tmp_path, capsys):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(_raw_config(), sort_keys=False))
    _reset_data_backend()
    assert wallx_main(
        ["config", "validate", str(path), "--format", "json", "--dump-effective"]
    ) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["valid"] is True
    assert output["effective_config"]["config_version"] == 1

    raw = _raw_config() | {"debug": {"enable_mfU": True}}
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    assert wallx_main(["config", "validate", str(path)]) == 2
    assert "debug.enable_mfU" in capsys.readouterr().err


@pytest.mark.parametrize(
    "relative_path",
    [
        "configs/models/vap/optimized_infra.yaml",
        "configs/models/vap/benchmark_infra_test.yaml",
        "configs/models/uni/optimized_infra.yaml",
        "configs/models/vga/optimized_infra.yaml",
        "configs/models/vga_35b/stage_a.yaml",
        "configs/models/vga_35b/stage_b.yaml",
    ],
)
def test_optimized_recipes_are_strictly_loadable(relative_path, monkeypatch):
    for name in (
        "X2ROBOT_DATASET_ROOT",
        "VAP_TEXT_FEATURE_CACHE_PATH",
        "UNI_ASSETS",
        "UNI_MANIFEST",
        "UNI_OUTPUT",
        "VAP_OUTPUT",
        "PREPARED_DIR",
        "VAP_DATA_CONFIG",
        "VAP_ACTION_STATS",
        "SAVE_PATH",
        "VGA_35B_ASSETS",
        "VGA_35B_MANIFEST",
        "VGA_35B_VIDEOS",
        "VGA_35B_OUTPUT",
        "VGA_35B_STAGE_A",
    ):
        monkeypatch.setenv(name, "/tmp")
    monkeypatch.setenv("XSQUARE_ROOT", str(REPO))
    _reset_data_backend()
    cfg = load_config(str(REPO / relative_path))
    assert cfg.config_version == 1
    assert cfg.debug.module_metrics is False
    assert cfg.debug.module_metrics_include_backward is False


def test_vap_production_and_benchmark_have_distinct_roles(monkeypatch):
    for name in (
        "X2ROBOT_DATASET_ROOT",
        "VAP_TEXT_FEATURE_CACHE_PATH",
        "VAP_OUTPUT",
        "VAP_DATA_CONFIG",
        "VAP_ACTION_STATS",
    ):
        monkeypatch.setenv(name, "/tmp")
    monkeypatch.setenv("XSQUARE_ROOT", str(REPO))

    _reset_data_backend()
    production = load_config(str(REPO / "configs/models/vap/optimized_infra.yaml"))
    _reset_data_backend()
    benchmark = load_config(
        str(REPO / "configs/models/vap/benchmark_infra_test.yaml")
    )

    # The optimized model and distributed semantics are shared; only the
    # production/benchmark runtime roles differ.
    assert asdict(production.model) == asdict(benchmark.model)
    assert asdict(production.distributed) == asdict(benchmark.distributed)
    assert asdict(production.hyperparams.optimizer) == asdict(
        benchmark.hyperparams.optimizer
    )
    assert production.hyperparams.batch_size_per_gpu == 8
    assert production.hyperparams.gradient_accumulation_steps == 1

    assert production.data.dataset_type == "x2robot_v2"
    assert production.data.dataset_config_path == "/tmp"
    assert production.debug.max_steps == 0
    assert production.hyperparams.scheduler.num_training_steps == 300000
    assert production.hyperparams.num_epoch == 20
    assert production.checkpoint.require_training_state is False
    assert production.checkpoint.resume_from is None
    assert production.checkpoint.restore_dataset_state is True
    assert production.logging.save_interval == 5000
    assert production.logging.epoch_save_interval == 1

    assert benchmark.data.dataset_type == "x2robot_v2_synthetic"
    assert benchmark.debug.max_steps == 50
    assert benchmark.hyperparams.scheduler.num_training_steps == 50
    assert benchmark.hyperparams.num_epoch == 1

    for cfg in (production, benchmark):
        assert cfg.debug.enable_mfu is False
        assert cfg.debug.module_metrics is False
        assert cfg.debug.module_metrics_include_backward is False


def test_rcm_recipe_is_strictly_loadable_with_profiling_disabled(monkeypatch):
    for name in (
        "VGA_RCM_TEACHER",
        "VGA_RCM_PRETRAINED",
        "VGA_RCM_PREPARED",
        "VGA_RCM_OUTPUT",
    ):
        monkeypatch.setenv(name, "/tmp")
    _reset_data_backend()
    cfg = load_config(str(REPO / "configs/models/vga/rcm.yaml"))
    assert cfg.hyperparams.algorithm == "rcm"
    assert cfg.hyperparams.optimizer.betas == (0.0, 0.999)
    assert cfg.hyperparams.scheduler.scheduler_type == "constant"
    assert cfg.debug.module_metrics is False
    assert cfg.debug.module_metrics_include_backward is False
