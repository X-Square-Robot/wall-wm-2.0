from __future__ import annotations

import os

from wall_x.config.data_config import DataConfig
from wall_x.config.infra_config import DebugConfig
from wall_x.config.loader import _build_train_config, dump_config, load_config
from wall_x.data.backends.synthetic_vap.config import SyntheticVAPDataConfig

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BENCHMARK_CONFIG = os.path.join(
    REPO_ROOT,
    "configs/models/vap/benchmark_infra_test.yaml",
)


def _load_benchmark_config(monkeypatch):
    monkeypatch.setenv("X2ROBOT_DATASET_ROOT", "/tmp")
    monkeypatch.setenv("XSQUARE_ROOT", REPO_ROOT)
    monkeypatch.setenv("VAP_TEXT_FEATURE_CACHE_PATH", "/tmp/text.pt")
    monkeypatch.setenv("VAP_ACTION_STATS", "/tmp/action_stats.json")
    monkeypatch.setenv("VAP_OUTPUT", "/tmp/vap-output")
    return load_config(BENCHMARK_CONFIG)


def test_h2d_prefetch_default_and_roundtrip(monkeypatch):
    assert DataConfig().h2d_prefetch is False
    assert SyntheticVAPDataConfig().h2d_prefetch is True

    cfg = _load_benchmark_config(monkeypatch)
    assert cfg.data.h2d_prefetch is True

    dumped = dump_config(cfg)
    assert dumped["data"]["h2d_prefetch"] is True

    cfg2 = _build_train_config(dumped, source="<h2d-roundtrip>")
    assert cfg2.data.h2d_prefetch is True
    assert dump_config(cfg2)["data"]["h2d_prefetch"] is True


def test_torch_compile_config_fields_and_roundtrip(monkeypatch):
    defaults = DebugConfig()
    assert defaults.torch_compile is False
    assert defaults.torch_compile_backend == "inductor"
    assert defaults.torch_compile_mode == "default"
    assert defaults.torch_compile_dynamic is False
    assert defaults.torch_compile_fullgraph is False

    cfg = _load_benchmark_config(monkeypatch)
    # VAP compiles blocks locally; the deprecated global debug compile flag
    # remains off. The roundtrip must preserve that distinction.
    assert cfg.debug.torch_compile is False
    assert cfg.debug.torch_compile_backend == "inductor"
    assert cfg.debug.torch_compile_mode == "default"
    assert cfg.debug.torch_compile_dynamic is False
    assert cfg.debug.torch_compile_fullgraph is False

    dumped = dump_config(cfg)
    assert dumped["debug"]["torch_compile"] is False
    assert dumped["debug"]["torch_compile_backend"] == "inductor"
    assert dumped["debug"]["torch_compile_mode"] == "default"
    assert dumped["debug"]["torch_compile_dynamic"] is False
    assert dumped["debug"]["torch_compile_fullgraph"] is False

    cfg2 = _build_train_config(dumped, source="<compile-roundtrip>")
    assert cfg2.debug.torch_compile is False
    assert cfg2.debug.torch_compile_backend == "inductor"
    assert cfg2.debug.torch_compile_mode == "default"
    assert cfg2.debug.torch_compile_dynamic is False
    assert cfg2.debug.torch_compile_fullgraph is False
