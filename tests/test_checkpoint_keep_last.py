"""checkpoint.keep_last: only <epoch>_<step> directories are pruned, newest by step, the
checkpoint just written always kept; 0 keeps everything."""

import os

from wall_x.config.infra_config import CheckpointConfig
from wall_x.trainer.fsdp_trainer.checkpoint_io import (
    prune_step_checkpoints,
    stale_step_checkpoints,
)


def _tree(tmp_path, names):
    for name in names:
        (tmp_path / name).mkdir()
        (tmp_path / name / "model.safetensors").write_bytes(b"x")
    (tmp_path / "training_log_1.log").write_text("log")
    return str(tmp_path)


def test_default_keeps_everything(tmp_path):
    assert CheckpointConfig().keep_last == 0
    root = _tree(tmp_path, ["0_5000", "1_10000"])
    assert stale_step_checkpoints(root, 0, os.path.join(root, "1_10000")) == []


def test_keeps_the_newest_by_step_and_nothing_else_is_touched(tmp_path):
    root = _tree(tmp_path, ["0_5000", "1_10000", "2_15000", "vis", "3"])
    removed = prune_step_checkpoints(root, 2, os.path.join(root, "2_15000"))
    assert sorted(os.path.basename(p) for p in removed) == ["0_5000"]
    assert sorted(os.listdir(root)) == ["1_10000", "2_15000", "3", "training_log_1.log", "vis"]


def test_the_checkpoint_just_written_is_kept_even_with_a_lower_step(tmp_path):
    # a fresh run in a save_path that still holds a later run's step dirs
    root = _tree(tmp_path, ["9_45000", "9_50000", "0_5000"])
    removed = prune_step_checkpoints(root, 2, os.path.join(root, "0_5000"))
    assert sorted(os.path.basename(p) for p in removed) == ["9_45000"]
    assert sorted(d for d in os.listdir(root) if d[0].isdigit()) == ["0_5000", "9_50000"]


def test_step_order_is_numeric(tmp_path):
    root = _tree(tmp_path, ["0_900", "1_10000", "1_20000"])
    assert [os.path.basename(p) for p in stale_step_checkpoints(root, 1, os.path.join(root, "1_20000"))] == ["0_900", "1_10000"]
