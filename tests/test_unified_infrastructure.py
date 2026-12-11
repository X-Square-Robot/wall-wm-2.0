import os
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from safetensors.torch import save_file

from wall_x.trainer.fsdp_trainer.checkpoint_io import load_weights
from wall_x.trainer.optimizer.utils import build_lr_param_groups, resolve_lr_group_configs
from wall_x.trainer.utils.data import CUDAPrefetcher


class _Expanded(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Parameter(torch.tensor(4.0))
        self.added = nn.Parameter(torch.tensor(9.0))


def test_strict_warm_start_and_explicit_missing_allowlist(tmp_path):
    source = {"base": torch.tensor(2.0)}
    path = tmp_path / "model.safetensors"
    save_file(source, str(path))
    with pytest.raises(RuntimeError, match="Missing key"):
        load_weights(model=_Expanded(), resume_config={"ckpt": str(path), "strict": True})
    model = _Expanded()
    load_weights(
        model=model,
        resume_config={
            "ckpt": str(path), "strict": True,
            "allowed_missing_keys": ("added",),
        },
    )
    assert model.base.item() == 2.0
    assert model.added.item() == 9.0
    with pytest.raises(ValueError, match="requires strict"):
        load_weights(
            model=model,
            resume_config={"ckpt": str(path), "allowed_missing_keys": ("added",)},
        )


def test_lr_group_require_all_rejects_unmatched_parameters():
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    base = SimpleNamespace(
        lr_groups=None, action_expert_learning_rate=None,
        action_lr_keywords=None, lr_groups_require_all=True,
    )
    with pytest.raises(ValueError, match="requires explicit"):
        resolve_lr_group_configs(base, [])
    group = SimpleNamespace(name="first", include=["0."], lr=1e-3, fail_on_empty=True)
    cfg = SimpleNamespace(
        lr_groups=[group], action_expert_learning_rate=None,
        action_lr_keywords=None, lr_groups_require_all=True,
        train_action_expert_only=False, weight_decay=0.0,
    )
    groups = resolve_lr_group_configs(cfg, [])
    with pytest.raises(ValueError, match="Unmatched trainable"):
        build_lr_param_groups(model, cfg, groups)


def test_cuda_prefetcher_preserves_order_and_contents():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    batches = [{"x": torch.full((2, 2), float(index))} for index in range(3)]
    prefetcher = CUDAPrefetcher(batches, torch.device("cuda:0"))
    actual = [batch["x"].cpu() for batch in prefetcher]
    assert len(actual) == 3
    for index, value in enumerate(actual):
        torch.testing.assert_close(value, batches[index]["x"])


def test_vap_lookahead_batches():
    from wall_x.trainer.adapters.vap_base_adapter import VAPBaseAdapter
    adapter = VAPBaseAdapter(cfg=SimpleNamespace())
    result = list(adapter.lookahead_batches(iter([1, 2, 3])))
    assert result == [(1, 2), (2, 3), (3, None)]
