import os
import pickle
import inspect
from types import SimpleNamespace

import pytest
import torch

from wall_x.config.loader import load_config
from wall_x.model.uni.adapter import UniAdapter
from wall_x.model.optimizations import apply_model_optimizations


def _config(tmp_path, demo):
    config = load_config(str(tmp_path / "tiny.yaml"))
    config.data.manifest = str(demo / "full.jsonl")
    config._raw_data["manifest"] = config.data.manifest
    return config


def _write_config(tmp_path):
    source = os.path.join(os.path.dirname(__file__), "../../configs/models/uni/tiny.yaml")
    target = tmp_path / "tiny.yaml"
    text = open(source).read()
    text = text.replace("${UNI_DEMO}", str(tmp_path / "demo"))
    text = text.replace("${UNI_OUTPUT}", str(tmp_path / "output"))
    target.write_text(text)
    return target


def test_model_registries_and_optimization_isolation(tmp_path, monkeypatch):
    from wall_x.trainer.adapters import ADAPTER_REGISTRY
    assert {"wan", "vap", "uni"} <= set(ADAPTER_REGISTRY)
    assert ADAPTER_REGISTRY["vap"].MODEL_TYPE == "vap"
    for name in ("VAP_TEXT_CAPACITY", "VAP_COMPILE_BLOCKS"):
        monkeypatch.setenv(name, os.environ.get(name, ""))
    apply_model_optimizations("vap", {"text_capacity": 64, "compile_blocks": True})
    assert os.environ["VAP_TEXT_CAPACITY"] == "64"
    assert os.environ["VAP_COMPILE_BLOCKS"] == "1"
    with pytest.raises(ValueError, match="Unknown model.optimizations"):
        apply_model_optimizations("wan", {"text_capacity": 64})
    with pytest.raises(ValueError, match="Unknown model.optimizations"):
        apply_model_optimizations("vap", {"mot_history_compact": True})
    with pytest.raises(ValueError, match="Unknown model.optimizations"):
        apply_model_optimizations("vap", {"xcompute_rope_full": True})


def test_unified_forward_backward_and_worker_pickle(tmp_path):
    demo = tmp_path / "demo"
    # Build the tiny public sample without invoking a subprocess.
    import json
    import numpy as np
    demo.mkdir()
    rng = np.random.default_rng(7)
    rows = []
    for index in range(4):
        frames = rng.integers(0, 256, size=(9, 32, 32, 3), dtype=np.uint8)
        action = rng.standard_normal((32, 7)).astype(np.float32)
        name = f"sample-{index}.npz"
        np.savez_compressed(
            demo / name, frames=frames, action=action,
            action_valid=np.ones(32, bool), frame_valid=np.ones(9, bool),
        )
        rows.append({"npz": name, "task": "DESKTOP_test", "instruction": f"task {index}"})
    (demo / "full.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    _write_config(tmp_path)
    cfg = _config(tmp_path, demo)
    cfg.data.prefetch_workers = 2
    adapter = UniAdapter(cfg=cfg)
    adapter._device = "cpu"
    model = adapter.create_model(None, None, adapter.build_model_config())
    dataset, loader, _ = adapter.load_dataset(None, None, 0, 1)
    pickle.dumps(loader.collate_fn)
    batch = next(iter(loader))
    torch.manual_seed(123)
    output = adapter.forward(model, batch)
    output["total_loss"].backward()
    assert output["total_loss"].isfinite()
    assert sum(p.grad is not None for p in model.parameters()) == 138
    assert int(model._tva_sample_cursor) == 1
    dataset.advance(1)
    state = dataset.dataset_state_dict()
    assert state["train_sampler"]["consumed"] == 1
    restored, resumed_loader, _ = adapter.load_dataset(
        None, None, 0, 1, dataset_state=state
    )
    resumed = next(iter(resumed_loader))
    assert resumed["_uni_next_cursor"] == 2
    assert restored.consumed == 1


def test_two_rank_resume_keeps_global_task_and_cursor_order(tmp_path):
    demo = tmp_path / "demo"
    demo.mkdir()
    import json
    import numpy as np
    for index in range(4):
        np.savez_compressed(
            demo / f"sample-{index}.npz",
            frames=np.zeros((9, 32, 32, 3), dtype=np.uint8),
            action=np.zeros((32, 7), dtype=np.float32),
            action_valid=np.ones(32, bool), frame_valid=np.ones(9, bool),
        )
    (demo / "full.jsonl").write_text("".join(
        json.dumps({"npz": f"sample-{i}.npz", "task": "DESKTOP_test", "instruction": "x"}) + "\n"
        for i in range(4)
    ))
    _write_config(tmp_path)
    cfg = _config(tmp_path, demo)
    cfg.data.prefetch_workers = 2
    adapter = UniAdapter(cfg=cfg)
    expected_tasks = (("tiv2a",), ("ti2a",))
    for rank in (0, 1):
        state = {
            "world_size": 2,
            "train_sampler": {"epoch": 0, "seed": 42, "consumed": 2},
        }
        _, loader, _ = adapter.load_dataset(
            None, None, rank, 2, dataset_state=state
        )
        iterator = iter(loader)
        first = next(iterator)
        assert first["_uni_next_cursor"] == 6
        assert first["_uni_tasks"] == expected_tasks[rank]
        second = next(iterator)
        assert second["_uni_next_cursor"] == 8


@pytest.mark.skipif(
    not os.environ.get("NATIVE_FLOW_SOURCE_ROOT"),
    reason="set NATIVE_FLOW_SOURCE_ROOT to the historical source repository for parity",
)
def test_source_repository_loss_metrics_and_gradients_are_exact(tmp_path):
    source_root = os.environ["NATIVE_FLOW_SOURCE_ROOT"]
    from mllm.config import build_model as build_source_model
    from mllm.core.tva_tasks import build_tva_sample_tasks
    from mllm.data import make_batch as make_source_batch, read_manifest

    demo = tmp_path / "demo"
    demo.mkdir()
    import json
    import numpy as np
    rng = np.random.default_rng(11)
    rows = []
    for index in range(2):
        frames = rng.integers(0, 256, size=(9, 32, 32, 3), dtype=np.uint8)
        action = rng.standard_normal((32, 7)).astype(np.float32)
        name = f"sample-{index}.npz"
        np.savez_compressed(
            demo / name, frames=frames, action=action,
            action_valid=np.ones(32, bool), frame_valid=np.ones(9, bool),
        )
        rows.append({"npz": name, "task": "DESKTOP_test", "instruction": f"task {index}"})
    (demo / "full.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    _write_config(tmp_path)
    cfg = _config(tmp_path, demo)
    adapter = UniAdapter(cfg=cfg)
    adapter._device = "cpu"
    unified = adapter.create_model(None, None, adapter.build_model_config())
    legacy_cfg = {
        "model": cfg.model.legacy_model_dict(),
        "data": dict(cfg._raw_data),
    }
    source = build_source_model(legacy_cfg, device="cpu")
    unified.chunk_ar.load_state_dict(source.state_dict(), strict=True)
    # Frozen codecs intentionally live outside uni's training state.
    unified.chunk_ar.text_encoder.load_state_dict(source.text_encoder.state_dict())

    source_rows = read_manifest(str(demo / "full.jsonl"))
    tasks = build_tva_sample_tasks(cfg.data.task_mix, 1, 0)
    options = ({"encode_prompt": False, "pin_memory": False}
               if "encode_prompt" in inspect.signature(make_source_batch).parameters else {})
    source_sample = make_source_batch(source_rows[:1], tasks, source, (32, 32), 7, **options)
    if "prompts" in source_sample:
        prompts = source_sample.pop("prompts")
        source_sample["context"], source_sample["context_mask"] = source.encode_prompt(prompts)
    _, loader, _ = adapter.load_dataset(None, None, 0, 1)
    unified_batch = next(iter(loader))
    for key in ("video", "action", "action_is_pad", "action_dof_mask", "image_is_pad"):
        torch.testing.assert_close(unified_batch[key], source_sample[key], rtol=0, atol=0)
    unified_context, unified_context_mask = unified.chunk_ar.encode_prompt(unified_batch["prompts"])
    torch.testing.assert_close(unified_context, source_sample["context"], rtol=0, atol=0)
    torch.testing.assert_close(unified_context_mask, source_sample["context_mask"], rtol=0, atol=0)
    torch.manual_seed(1234)
    source_loss, source_metrics = source.training_loss_tva(source_sample, tasks)
    source_loss.backward()
    torch.manual_seed(1234)
    unified_output = adapter.forward(unified, unified_batch)
    unified_output["total_loss"].backward()

    torch.testing.assert_close(unified_output["total_loss"], source_loss, rtol=0, atol=0)
    for key in source_metrics:
        torch.testing.assert_close(
            torch.as_tensor(unified_output["uni_metrics"][key]),
            torch.as_tensor(source_metrics[key]), rtol=0, atol=0,
        )
    source_grads = {name: p.grad for name, p in source.named_parameters()}
    for name, parameter in unified.chunk_ar.named_parameters():
        torch.testing.assert_close(parameter.grad, source_grads[name], rtol=0, atol=0)
