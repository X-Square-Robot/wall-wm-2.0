"""A whole dataset_type (norm_key) absent from the stats file is the silent
footgun: EVERY action/proprio key falls back to default_range, i.e. values pass
through un-normalized + clipped, silently corrupting the model's proprio/action
space. (Typical case in serving: the inference config defaults to
norm_key="domain_x" but the stats file only has "domain_e".)

Unlike a single missing key (which is intentional for e.g. rotation_6D), a
missing dataset_type must NOT be silent — it warns by default, raises under
strict_stats, and fires even with NO key_present_mask (the serving path never
passes a mask).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from x2robot_dataset_v2.common.normalizer import build_action_normalizer


@pytest.fixture()
def stats_file(tmp_path):
    """Stats has dataset_type 'domain_e' only (not 'domain_x')."""
    stats = {"domain_e": {"k": {"q001": [0.0], "delta_001": [4.5]}}}
    p = tmp_path / "stats.json"
    p.write_text(json.dumps(stats))
    return str(p)


def _make(stats_file, strict_stats=False):
    return build_action_normalizer(
        {
            "stats_file": stats_file,
            "min_key": "q001",
            "delta_key": "delta_001",
            "strict_stats": strict_stats,
        },
        key_dims={"k": 1},
    )


def test_missing_dataset_type_warns_without_mask(stats_file, caplog):
    """No mask (serving path) + whole dataset_type absent -> loud WARNING."""
    norm = _make(stats_file, strict_stats=False)
    with caplog.at_level("WARNING"):
        norm.normalize(np.zeros((1, 1)), ["k"], "domain_x")  # no key_present_mask
    assert "has NO entry for dataset_type" in caplog.text
    assert "domain_x" in caplog.text


def test_missing_dataset_type_raises_strict(stats_file):
    """strict_stats=True + whole dataset_type absent -> KeyError."""
    norm = _make(stats_file, strict_stats=True)
    with pytest.raises(KeyError, match="domain_x"):
        norm.normalize(np.zeros((1, 1)), ["k"], "domain_x")


def test_present_dataset_type_does_not_warn(stats_file, caplog):
    """A present dataset_type must NOT trigger the missing-dataset_type warning."""
    norm = _make(stats_file, strict_stats=False)
    with caplog.at_level("WARNING"):
        norm.normalize(np.zeros((1, 1)), ["k"], "domain_e")
    assert "has NO entry for dataset_type" not in caplog.text


def test_missing_dataset_type_also_fires_on_unnormalize(stats_file, caplog):
    """Action unnormalize uses the same params path -> also warns."""
    norm = _make(stats_file, strict_stats=False)
    with caplog.at_level("WARNING"):
        norm.unnormalize(np.zeros((1, 1)), ["k"], "domain_x")
    assert "has NO entry for dataset_type" in caplog.text
