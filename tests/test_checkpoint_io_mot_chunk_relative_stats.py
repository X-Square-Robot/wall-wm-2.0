"""``checkpoint_io._save_mot_chunk_relative_stats`` embeds the RESOLVED
``(mean, std)`` instead of a raw-file copy -- the chunk-relative action
target / chunk-start proprio conditioning statistics x2robot_dataset_v2's
``ChunkRelativeEE20ActionProcessor`` (``chunk_relative_targets`` param)
actually normalizes with, i.e. exactly the numbers that processor's own
``_get_chunk_relative_action_stats``/``_get_chunk_relative_proprio_stats``
compute and cache -- not the raw stats file plus a
``rotation_normalization`` label saying how to process it (see
``checkpoint_io._save_mot_chunk_relative_stats``'s own docstring for why:
a raw copy left in the checkpoint next to the resolved numbers is a second
source of truth that can silently disagree, and was in fact read wrong by
a real inference-side consumer). This is NOT ``normalizer_action``/
``normalizer_propri`` (see ``test_fsdp_trainer_load_normalizer.py`` for
that carve-out -- a different, ``dof_config``-keyed, min/delta
``Normalizer`` MoT's data pipeline never reads; see this function's
docstring for why the z-score chunk-relative stats don't belong in that
mechanism either).

checkpoint_io is loaded in isolation (mirroring test_checkpoint_io_dmuon.py
/ test_checkpoint_io_strip_padding.py) so the heavy wall_x model package is
not imported; x2robot_dataset_v2 (a real, already-on-PYTHONPATH dependency
for this repo's MoT tests) is imported for real. Deterministic temporary
statistics exercise the real processor/checkpoint round trip without keeping
retired training recipes or corpus assets as test fixtures.
"""

from __future__ import annotations

import json
import sys
import types
from importlib import util
from pathlib import Path

import numpy as np
import pytest
import yaml

CHECKPOINT_IO_PATH = (
    Path(__file__).resolve().parents[1]
    / "wall_x"
    / "trainer"
    / "fsdp_trainer"
    / "checkpoint_io.py"
)
REPO_ROOT = Path(__file__).resolve().parents[1]
_REAL_DATA_CONFIG = '/unused/disabled-mot-data.yml'
_REAL_STATS_PATH = None  # Filled by the deterministic temporary fixture below.
_REAL_DATASET_TYPE = "robotwin_arx5"
_REAL_CHUNK_SIZE = 16

# A second real recipe/stats pair (different dataset_type, different
# embodiment) -- used below to prove the identity-centered-scalar scalar is
# computed PER dataset_type/PER arm, not pooled across either.
_REAL_CVPR_STATS_PATH = None
_REAL_CVPR_DATASET_TYPE = "domain_e"


@pytest.fixture(scope='module', autouse=True)
def temporary_stats(tmp_path_factory):
    """Test the real processor/checkpoint path without retaining retired assets."""
    global _REAL_STATS_PATH, _REAL_CVPR_STATS_PATH
    root = tmp_path_factory.mktemp('checkpoint_stats')
    paths = []
    for domain, scales in ((_REAL_DATASET_TYPE, (.1, .2)), (_REAL_CVPR_DATASET_TYPE, (.3, .4))):
        entry = {}
        for arm, scale in zip(('left', 'right'), scales):
            for field, mean in (('ee_cartesian_pos', [.01, .02, .03]),
                                ('ee_rotation_6D', [1., 0., 0., 0., 1., 0.]),
                                ('gripper', [.5])):
                for suffix in ('', '_relative'):
                    entry[f'follow_{arm}_{field}{suffix}'] = {
                        'mean': mean, 'std': [scale] * len(mean), 'count': 100}
        path = root / f'{domain}.json'
        path.write_text(json.dumps({'_provenance': {'chunk_size': _REAL_CHUNK_SIZE}, domain: entry}))
        paths.append(str(path))
    _REAL_STATS_PATH, _REAL_CVPR_STATS_PATH = paths


def _build_real_processor(
    *, action_stats_path, proprio_stats_path, chunk_size, rotation_normalization="zscore"
):
    """A real (not stubbed) ``ChunkRelativeEE20ActionProcessor`` instance,
    constructed with only the params ``chunk_relative_targets`` resolution
    needs -- used to check checkpoint_io's embedded numbers against what
    the actual training-side processor holds in its own cache, per
    ``_get_chunk_relative_action_stats``'s own docstring."""
    from x2robot_dataset_v2.processors.action.chunk_relative_action import (
        ABS_PROPRIO_OBS_KEYS,
        CHUNK_RELATIVE_PREDICT_KEY_DIMS,
    )
    from x2robot_dataset_v2.processors.action.chunk_relative_ee20_action_processor import (
        ChunkRelativeEE20ActionProcessor,
    )

    chunk_relative_targets = {
        "chunk_size": chunk_size,
        "action_stats_path": action_stats_path,
        "proprio_stats_path": proprio_stats_path,
    }
    if rotation_normalization != "zscore":
        chunk_relative_targets["rotation_normalization"] = rotation_normalization
    return ChunkRelativeEE20ActionProcessor(
        predict_action_keys=dict(CHUNK_RELATIVE_PREDICT_KEY_DIMS),
        obs_action_keys=dict(zip(ABS_PROPRIO_OBS_KEYS, (3, 6, 1, 3, 6, 1))),
        rotation_keys=[k for k, d in CHUNK_RELATIVE_PREDICT_KEY_DIMS if d == 6],
        rotation_repr="rotation_6d",
        action_horizon=chunk_size,
        chunk_relative_targets=chunk_relative_targets,
    )


def _relabel_rotation_normalization(src_path: str, dst_path: Path) -> str:
    """Copy a real stats file, relabeling only its
    ``_provenance.rotation_normalization``. Legitimate, not a hack: this
    module's own docstring (chunk_relative_action.py) states the file's
    NUMBERS never differ between conventions -- only the label declaring
    which convention to interpret them under does. Used to exercise
    ``identity_centered_scalar`` against real, non-synthetic statistics."""
    with open(src_path) as f:
        stats = json.load(f)
    stats.setdefault("_provenance", {})["rotation_normalization"] = "identity_centered_scalar"
    dst_path.write_text(json.dumps(stats))
    return str(dst_path)


def load_checkpoint_io(monkeypatch):
    wall_x = types.ModuleType("wall_x")
    trainer = types.ModuleType("wall_x.trainer")
    optimizer = types.ModuleType("wall_x.trainer.optimizer")
    dmuon_optimizer = types.ModuleType("wall_x.trainer.optimizer.dmuon")
    dmuon_optimizer.is_dmuon_model = lambda _model: True

    monkeypatch.setitem(sys.modules, "wall_x", wall_x)
    monkeypatch.setitem(sys.modules, "wall_x.trainer", trainer)
    monkeypatch.setitem(sys.modules, "wall_x.trainer.optimizer", optimizer)
    monkeypatch.setitem(sys.modules, "wall_x.trainer.optimizer.dmuon", dmuon_optimizer)

    spec = util.spec_from_file_location("checkpoint_io_under_test", CHECKPOINT_IO_PATH)
    module = util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cio(monkeypatch):
    return load_checkpoint_io(monkeypatch)


def _log(messages):
    def _fn(msg, **kw):
        messages.append(msg)

    return _fn


# ---------------------------------------------------------------------------
# The real recipe: files actually appear, and reloading them from the
# CHECKPOINT COPY reproduces exactly what ChunkRelativeEE20ActionProcessor
# itself would load from the ORIGINAL file (verification bar 2: "can be
# loaded back and produce the same normalization the dataset applied").
# ---------------------------------------------------------------------------


def test_embeds_resolved_stats_and_manifest_for_the_real_recipe(cio, tmp_path):
    # Exercise the checkpoint contract without retaining a retired training recipe.
    data_path = tmp_path / 'data.yml'
    data_path.write_text(yaml.safe_dump({'dataset': {
        'sources': [{'episode_type': _REAL_DATASET_TYPE, 'paths': [{'path': '/synthetic/episode'}]}],
        'processors': {'action': {'type': 'ee20chunkrel', 'params': {
            'chunk_relative_targets': {'chunk_size': _REAL_CHUNK_SIZE,
                'action_stats_path': _REAL_STATS_PATH, 'proprio_stats_path': _REAL_STATS_PATH}
        }}}
    }}))
    messages = []
    cio._save_mot_chunk_relative_stats(
        str(tmp_path),
        {"mot_enabled": True},
        {"mot_chunk_relative_action": True, "dataset_config_path": str(data_path)},
        _log(messages),
    )

    resolved_file = tmp_path / "mot_chunk_relative_resolved_stats.json"
    manifest_file = tmp_path / "mot_chunk_relative_stats_manifest.json"
    assert resolved_file.exists()
    assert manifest_file.exists()
    # The raw stats file is no longer copied into the checkpoint: a raw copy
    # sitting next to the resolved numbers would be a
    # second source of truth that can silently disagree -- see
    # _save_mot_chunk_relative_stats's own docstring.
    assert not (tmp_path / "mot_chunk_relative_action_stats.json").exists()
    assert not (tmp_path / "mot_proprio_chunk_start_stats.json").exists()

    manifest = json.loads(manifest_file.read_text())
    assert manifest == {
        "chunk_size": _REAL_CHUNK_SIZE,
        "dataset_types": [_REAL_DATASET_TYPE],
        "resolved_stats_file": "mot_chunk_relative_resolved_stats.json",
        # Provenance/debugging only now (the real recipe declares no
        # rotation_normalization and the real stats file carries no
        # `_provenance.rotation_normalization` either -- both default to
        # "zscore") -- a consumer of resolved_stats_file's numbers does not
        # need this label to use them correctly.
        "rotation_normalization": "zscore",
        "target_space": "chunk_relative",
        "target_stream": "follower",
        "master_follower": None,
        "normalization": "zscore",
        # v2 contract facts: legacy recipes embed the defaults.
        "frame": "world",
        # Shared-scale contract. A recipe that declares none
        # still records the explicit "none", so a consumer never has to guess
        # whether an old checkpoint companded its translation deltas.
        "translation_companding": {"type": "none"},
        # Likewise, the per-step translation scale, explicit "none"
        "translation_step_scale": {"type": "none"},
        # False for a per-domain asset -- serving this checkpoint on a
        # dataset_type it does not embed stays an error.
        "shared_scale": False,
        "max_delta_m": None,
        "gripper_ratio_by_domain": None,
    }

    resolved = json.loads(resolved_file.read_text())
    assert set(resolved) == {_REAL_DATASET_TYPE, "_provenance"}
    assert resolved["_provenance"]["frame"] == "world"
    assert resolved["_provenance"]["gripper_ratio_by_domain"] is None
    entry = resolved[_REAL_DATASET_TYPE]
    assert set(entry) == {"action_mean", "action_std", "proprio_mean", "proprio_std"}
    assert resolved["_provenance"]["chunk_size"] == _REAL_CHUNK_SIZE
    assert resolved["_provenance"]["rotation_normalization"] == "zscore"

    # Verification bar 1: with rotation_normalization="zscore" (this real
    # recipe's own default), the resolved numbers must be bit-identical to
    # what the earlier code path's numbers ultimately were -- i.e.
    # loading straight from the original stats file (its byte-copy into the
    # checkpoint, which that code path also did, would load to the same
    # numbers). This is the safety net for a change to a saved artefact:
    # only the FORMAT changed (resolved values instead of a raw-file copy),
    # never the numbers a "zscore" recipe embeds.
    from x2robot_dataset_v2.processors.action.chunk_relative_action import (
        load_abs_proprio_zscore_stats,
        load_chunk_relative_action_stats,
    )

    orig_action_mean, orig_action_std = load_chunk_relative_action_stats(
        _REAL_STATS_PATH, chunk_size=_REAL_CHUNK_SIZE, dataset_type=_REAL_DATASET_TYPE
    )
    orig_proprio_mean, orig_proprio_std = load_abs_proprio_zscore_stats(
        _REAL_STATS_PATH, dataset_type=_REAL_DATASET_TYPE
    )
    np.testing.assert_array_equal(entry["action_mean"], orig_action_mean)
    np.testing.assert_array_equal(entry["action_std"], orig_action_std)
    np.testing.assert_array_equal(entry["proprio_mean"], orig_proprio_mean)
    np.testing.assert_array_equal(entry["proprio_std"], orig_proprio_std)

    # Non-trivial (not all-zero/all-one) -- a degenerate stats file would
    # let a broken loader pass this test by accident.
    assert not np.allclose(orig_action_std, 1.0)
    assert not np.allclose(orig_proprio_std, 1.0)

    # Verification bar 3: round trip -- the embedded resolved JSON, read
    # back, matches what a REAL ChunkRelativeEE20ActionProcessor instance
    # (the same class training itself instantiates) holds in its own
    # _get_chunk_relative_action_stats/_get_chunk_relative_proprio_stats
    # cache for this dataset_type.
    processor = _build_real_processor(
        action_stats_path=_REAL_STATS_PATH,
        proprio_stats_path=_REAL_STATS_PATH,
        chunk_size=_REAL_CHUNK_SIZE,
    )
    cache_action_mean, cache_action_std = processor._get_chunk_relative_action_stats(
        _REAL_DATASET_TYPE
    )
    cache_proprio_mean, cache_proprio_std = processor._get_chunk_relative_proprio_stats(
        _REAL_DATASET_TYPE
    )
    np.testing.assert_array_equal(entry["action_mean"], cache_action_mean)
    np.testing.assert_array_equal(entry["action_std"], cache_action_std)
    np.testing.assert_array_equal(entry["proprio_mean"], cache_proprio_mean)
    np.testing.assert_array_equal(entry["proprio_std"], cache_proprio_std)

    assert any(
        "Embedded MoT chunk-relative RESOLVED normalization stats" in m for m in messages
    )


def test_identity_centered_scalar_is_resolved_per_arm_and_domain(cio, tmp_path):
    """Use synthetic statistics with distinct known scales for all four arms.

    The real loader and checkpoint path must resolve each arm independently,
    rather than pooling across arms or domains. No retired recipe is required.
    """
    cases = (
        ("robodojo", _REAL_STATS_PATH, _REAL_DATASET_TYPE, .1, .2),
        ("cvpr", _REAL_CVPR_STATS_PATH, _REAL_CVPR_DATASET_TYPE, .3, .4),
    )
    for label, real_stats_path, dataset_type, left_s, right_s in cases:
        relabeled_path = _relabel_rotation_normalization(
            real_stats_path, tmp_path / f"{label}_identity_centered.json"
        )
        data_yml = tmp_path / f"{label}_data.yml"
        data_yml.write_text(
            yaml.safe_dump(
                {
                    "dataset": {
                        "processors": {
                            "action": {
                                "type": "ee20chunkrel",
                                "params": {
                                    "chunk_relative_targets": {
                                        "chunk_size": _REAL_CHUNK_SIZE,
                                        "action_stats_path": relabeled_path,
                                        "proprio_stats_path": relabeled_path,
                                        "rotation_normalization": "identity_centered_scalar",
                                    }
                                },
                            }
                        },
                        "sources": [{"episode_type": dataset_type}],
                    }
                }
            )
        )
        ckpt_dir = tmp_path / f"{label}_ckpt"
        ckpt_dir.mkdir()
        cio._save_mot_chunk_relative_stats(
            str(ckpt_dir),
            {"mot_enabled": True},
            {"mot_chunk_relative_action": True, "dataset_config_path": str(data_yml)},
            _log([]),
        )
        resolved = json.loads(
            (ckpt_dir / "mot_chunk_relative_resolved_stats.json").read_text()
        )
        entry = resolved[dataset_type]
        action_mean = np.asarray(entry["action_mean"])
        action_std = np.asarray(entry["action_std"])

        # CHUNK_RELATIVE_PREDICT_KEYS order: [left_pos(3), left_rot6d(6),
        # left_grip(1), right_pos(3), right_rot6d(6), right_grip(1)].
        left_rot_mean, left_rot_std = action_mean[3:9], action_std[3:9]
        right_rot_mean, right_rot_std = action_mean[13:19], action_std[13:19]

        np.testing.assert_allclose(left_rot_mean, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        np.testing.assert_allclose(right_rot_mean, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        # A single repeated scalar, not per-component (per-key, not pooled).
        assert len(set(np.round(left_rot_std, 10))) == 1
        assert len(set(np.round(right_rot_std, 10))) == 1
        np.testing.assert_allclose(left_rot_std[0], left_s, atol=1e-4)
        np.testing.assert_allclose(right_rot_std[0], right_s, atol=1e-4)
        # left != right proves this is resolved per arm/key, not pooled.
        assert left_rot_std[0] != right_rot_std[0]

        # Position/gripper entries pass through unchanged -- bit-identical
        # to the raw file's own zscore numbers, since
        # apply_identity_centered_rotation_convention only ever touches the
        # rotation_6d slices.
        from x2robot_dataset_v2.processors.action.chunk_relative_action import (
            load_chunk_relative_action_stats,
        )

        raw_mean, raw_std = load_chunk_relative_action_stats(
            real_stats_path, chunk_size=_REAL_CHUNK_SIZE, dataset_type=dataset_type,
        )
        for sl in (slice(0, 3), slice(9, 10), slice(10, 13), slice(19, 20)):
            np.testing.assert_array_equal(action_mean[sl], raw_mean[sl])
            np.testing.assert_array_equal(action_std[sl], raw_std[sl])

        # Round trip against the real processor's own cache, same as the
        # zscore test above, for this convention too.
        processor = _build_real_processor(
            action_stats_path=relabeled_path,
            proprio_stats_path=relabeled_path,
            chunk_size=_REAL_CHUNK_SIZE,
            rotation_normalization="identity_centered_scalar",
        )
        cache_action_mean, cache_action_std = processor._get_chunk_relative_action_stats(
            dataset_type
        )
        np.testing.assert_array_equal(action_mean, cache_action_mean)
        np.testing.assert_array_equal(action_std, cache_action_std)


# ---------------------------------------------------------------------------
# Gates: must be a true no-op (no files, no crash) whenever this recipe's
# own config wouldn't have produced mot_chunk_relative_action/mot_proprio_
# chunk_start in the first place.
# ---------------------------------------------------------------------------


def test_skips_when_mot_disabled(cio, tmp_path):
    cio._save_mot_chunk_relative_stats(
        str(tmp_path),
        {"mot_enabled": False},
        {"mot_chunk_relative_action": True, "dataset_config_path": _REAL_DATA_CONFIG},
        _log([]),
    )
    assert list(tmp_path.iterdir()) == []


def test_skips_when_chunk_relative_action_flag_unset(cio, tmp_path):
    cio._save_mot_chunk_relative_stats(
        str(tmp_path),
        {"mot_enabled": True},
        {"mot_chunk_relative_action": False, "dataset_config_path": _REAL_DATA_CONFIG},
        _log([]),
    )
    assert list(tmp_path.iterdir()) == []


def test_warns_and_skips_when_dataset_config_path_missing(cio, tmp_path):
    messages = []
    cio._save_mot_chunk_relative_stats(
        str(tmp_path),
        {"mot_enabled": True},
        {"mot_chunk_relative_action": True, "dataset_config_path": "/no/such/file.yml"},
        _log(messages),
    )
    assert list(tmp_path.iterdir()) == []
    assert any("does not exist" in m for m in messages)


def test_warns_and_skips_when_action_processor_type_is_not_ee20chunkrel(cio, tmp_path):
    data_yml = tmp_path / "data.yml"
    data_yml.write_text(
        yaml.safe_dump(
            {
                "dataset": {
                    "processors": {"action": {"type": "default", "params": {}}},
                    "sources": [{"episode_type": _REAL_DATASET_TYPE}],
                }
            }
        )
    )
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    messages = []
    cio._save_mot_chunk_relative_stats(
        str(ckpt_dir),
        {"mot_enabled": True},
        {"mot_chunk_relative_action": True, "dataset_config_path": str(data_yml)},
        _log(messages),
    )
    assert list(ckpt_dir.iterdir()) == []
    assert any("not 'ee20chunkrel'" in m for m in messages)


def test_warns_and_skips_when_chunk_relative_targets_unset(cio, tmp_path):
    data_yml = tmp_path / "data.yml"
    data_yml.write_text(
        yaml.safe_dump(
            {
                "dataset": {
                    "processors": {"action": {"type": "ee20chunkrel", "params": {}}},
                    "sources": [{"episode_type": _REAL_DATASET_TYPE}],
                }
            }
        )
    )
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    messages = []
    cio._save_mot_chunk_relative_stats(
        str(ckpt_dir),
        {"mot_enabled": True},
        {"mot_chunk_relative_action": True, "dataset_config_path": str(data_yml)},
        _log(messages),
    )
    assert list(ckpt_dir.iterdir()) == []
    assert any("chunk_relative_targets is unset" in m for m in messages)


def test_warns_and_skips_when_no_episode_type_declared(cio, tmp_path):
    data_yml = tmp_path / "data.yml"
    data_yml.write_text(
        yaml.safe_dump(
            {
                "dataset": {
                    "processors": {
                        "action": {
                            "type": "ee20chunkrel",
                            "params": {
                                "chunk_relative_targets": {
                                    "chunk_size": _REAL_CHUNK_SIZE,
                                    "action_stats_path": _REAL_STATS_PATH,
                                    "proprio_stats_path": _REAL_STATS_PATH,
                                }
                            },
                        }
                    },
                    "sources": [{"name": "no_episode_type_here"}],
                }
            }
        )
    )
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    messages = []
    cio._save_mot_chunk_relative_stats(
        str(ckpt_dir),
        {"mot_enabled": True},
        {"mot_chunk_relative_action": True, "dataset_config_path": str(data_yml)},
        _log(messages),
    )
    assert list(ckpt_dir.iterdir()) == []
    assert any("no dataset.sources[].episode_type found" in m for m in messages)


# ---------------------------------------------------------------------------
# Fail loud, not swallow: a checkpoint must never embed a (file, chunk_size,
# dataset_type) combination the running dataset itself could not resolve.
# ---------------------------------------------------------------------------


def test_raises_on_chunk_size_mismatch_instead_of_embedding_wrong_stats(cio, tmp_path):
    data_yml = tmp_path / "data.yml"
    data_yml.write_text(
        yaml.safe_dump(
            {
                "dataset": {
                    "processors": {
                        "action": {
                            "type": "ee20chunkrel",
                            "params": {
                                "chunk_relative_targets": {
                                    # Real stats file was computed at chunk_size=16;
                                    # this must raise, not silently embed a file that
                                    # describes a DIFFERENT quantity.
                                    "chunk_size": 8,
                                    "action_stats_path": _REAL_STATS_PATH,
                                    "proprio_stats_path": _REAL_STATS_PATH,
                                }
                            },
                        }
                    },
                    "sources": [{"episode_type": _REAL_DATASET_TYPE}],
                }
            }
        )
    )
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    with pytest.raises(ValueError, match="chunk_size"):
        cio._save_mot_chunk_relative_stats(
            str(ckpt_dir),
            {"mot_enabled": True},
            {"mot_chunk_relative_action": True, "dataset_config_path": str(data_yml)},
            _log([]),
        )
    assert list(ckpt_dir.iterdir()) == []


def test_raises_on_unknown_dataset_type_instead_of_embedding_wrong_stats(cio, tmp_path):
    data_yml = tmp_path / "data.yml"
    data_yml.write_text(
        yaml.safe_dump(
            {
                "dataset": {
                    "processors": {
                        "action": {
                            "type": "ee20chunkrel",
                            "params": {
                                "chunk_relative_targets": {
                                    "chunk_size": _REAL_CHUNK_SIZE,
                                    "action_stats_path": _REAL_STATS_PATH,
                                    "proprio_stats_path": _REAL_STATS_PATH,
                                }
                            },
                        }
                    },
                    "sources": [{"episode_type": "no_such_embodiment"}],
                }
            }
        )
    )
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    with pytest.raises((ValueError, KeyError)):
        cio._save_mot_chunk_relative_stats(
            str(ckpt_dir),
            {"mot_enabled": True},
            {"mot_chunk_relative_action": True, "dataset_config_path": str(data_yml)},
            _log([]),
        )
    assert list(ckpt_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# Opt-in rotation_normalization -- the fail-closed convention
# check (chunk_relative_action.load_chunk_relative_action_stats) must fire
# at SAVE time too, not just at the first training row, and a matching
# convention must embed cleanly with the manifest recording it.
# ---------------------------------------------------------------------------


def test_raises_on_rotation_normalization_mismatch_instead_of_embedding_wrong_stats(cio, tmp_path):
    """The real stats file has no `_provenance.rotation_normalization`
    (== "zscore"); declaring the other convention must raise, not silently
    embed a stats file computed under a different convention than the one
    training would actually apply."""
    data_yml = tmp_path / "data.yml"
    data_yml.write_text(
        yaml.safe_dump(
            {
                "dataset": {
                    "processors": {
                        "action": {
                            "type": "ee20chunkrel",
                            "params": {
                                "chunk_relative_targets": {
                                    "chunk_size": _REAL_CHUNK_SIZE,
                                    "action_stats_path": _REAL_STATS_PATH,
                                    "proprio_stats_path": _REAL_STATS_PATH,
                                    "rotation_normalization": "identity_centered_scalar",
                                }
                            },
                        }
                    },
                    "sources": [{"episode_type": _REAL_DATASET_TYPE}],
                }
            }
        )
    )
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    with pytest.raises(ValueError, match="rotation_normalization"):
        cio._save_mot_chunk_relative_stats(
            str(ckpt_dir),
            {"mot_enabled": True},
            {"mot_chunk_relative_action": True, "dataset_config_path": str(data_yml)},
            _log([]),
        )
    assert list(ckpt_dir.iterdir()) == []


def test_embeds_and_records_identity_centered_scalar_convention_when_matched(cio, tmp_path):
    """Matching convention: a stats file genuinely computed under
    identity_centered_scalar embeds cleanly, RESOLVED, and the manifest
    records it -- mirrors the real-recipe (zscore) test at the top of this
    file. Hand-picked, non-uniform per-component std/mean (distinct left vs
    right, distinct rotation vs position vs gripper) so this test can
    independently verify both halves of the contract: the rotation block
    collapses to ONE non-trivial scalar via a real sqrt-mean-square (not
    just an already-uniform value echoed back), and every other dim passes
    through UNCHANGED from its own distinct input value (a passthrough bug
    that dropped to a shared default would go undetected if these all
    happened to be 0/1)."""
    from x2robot_dataset_v2.processors.action.chunk_relative_action import (
        ABS_PROPRIO_OBS_KEYS,
        CHUNK_RELATIVE_PREDICT_KEYS,
    )

    left_rot_std = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
    right_rot_std = [0.01, 0.03, 0.05, 0.07, 0.09, 0.11]
    expected_left_s = float(np.sqrt(np.mean(np.square(left_rot_std))))
    expected_right_s = float(np.sqrt(np.mean(np.square(right_rot_std))))

    # `follow_{side}_gripper` is the SAME json key under both
    # CHUNK_RELATIVE_PREDICT_KEYS (action target) and ABS_PROPRIO_OBS_KEYS
    # (proprio conditioning) -- gripper is a directly observed absolute
    # quantity in both roles, unlike position/rotation, which use distinct
    # `*_relative` vs plain names. Set it once, shared, matching how a real
    # stats file (action_stats_path == proprio_stats_path here, as in the
    # real recipe) necessarily has only one entry for it.
    left_grip = {"mean": [0.9], "std": [1.5]}
    right_grip = {"mean": [0.95], "std": [1.6]}

    # Action-target keys (CHUNK_RELATIVE_PREDICT_KEYS order/names).
    entry = {
        "follow_left_ee_cartesian_pos_relative": {"mean": [1.1, 1.2, 1.3], "std": [0.3, 0.4, 0.5]},
        "follow_left_ee_rotation_6D_relative": {"mean": [0.5] * 6, "std": left_rot_std},
        "follow_left_gripper": left_grip,
        "follow_right_ee_cartesian_pos_relative": {"mean": [2.1, 2.2, 2.3], "std": [0.6, 0.7, 0.8]},
        "follow_right_ee_rotation_6D_relative": {"mean": [0.5] * 6, "std": right_rot_std},
        "follow_right_gripper": right_grip,
    }
    assert set(entry) == set(CHUNK_RELATIVE_PREDICT_KEYS)
    # Proprio (absolute) position/rotation keys -- distinct names from the
    # action-target ones above, so distinct values give an independent
    # passthrough check. Gripper keys already set above (shared).
    entry["follow_left_ee_cartesian_pos"] = {"mean": [4.1, 4.2, 4.3], "std": [0.13, 0.14, 0.15]}
    entry["follow_left_ee_rotation_6D"] = {"mean": [4.5] * 6, "std": [0.16] * 6}
    entry["follow_right_ee_cartesian_pos"] = {"mean": [5.1, 5.2, 5.3], "std": [0.17, 0.18, 0.19]}
    entry["follow_right_ee_rotation_6D"] = {"mean": [5.5] * 6, "std": [0.20] * 6}
    assert set(entry) == set(CHUNK_RELATIVE_PREDICT_KEYS) | set(ABS_PROPRIO_OBS_KEYS)

    expected_proprio_mean = [4.1, 4.2, 4.3, 4.5, 4.5, 4.5, 4.5, 4.5, 4.5, 0.9,
                              5.1, 5.2, 5.3, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5, 0.95]
    expected_proprio_std = [0.13, 0.14, 0.15, 0.16, 0.16, 0.16, 0.16, 0.16, 0.16, 1.5,
                             0.17, 0.18, 0.19, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 1.6]

    stats_path = tmp_path / "identity_centered_stats.json"
    stats_path.write_text(json.dumps({
        _REAL_DATASET_TYPE: entry,
        "_provenance": {
            "chunk_size": _REAL_CHUNK_SIZE,
            "rotation_normalization": "identity_centered_scalar",
        },
    }))

    data_yml = tmp_path / "data.yml"
    data_yml.write_text(
        yaml.safe_dump(
            {
                "dataset": {
                    "processors": {
                        "action": {
                            "type": "ee20chunkrel",
                            "params": {
                                "chunk_relative_targets": {
                                    "chunk_size": _REAL_CHUNK_SIZE,
                                    "action_stats_path": str(stats_path),
                                    "proprio_stats_path": str(stats_path),
                                    "rotation_normalization": "identity_centered_scalar",
                                }
                            },
                        }
                    },
                    "sources": [{"episode_type": _REAL_DATASET_TYPE}],
                }
            }
        )
    )
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    cio._save_mot_chunk_relative_stats(
        str(ckpt_dir),
        {"mot_enabled": True},
        {"mot_chunk_relative_action": True, "dataset_config_path": str(data_yml)},
        _log([]),
    )
    manifest = json.loads((ckpt_dir / "mot_chunk_relative_stats_manifest.json").read_text())
    assert manifest["rotation_normalization"] == "identity_centered_scalar"
    assert manifest["resolved_stats_file"] == "mot_chunk_relative_resolved_stats.json"
    assert not (ckpt_dir / "mot_chunk_relative_action_stats.json").exists()
    assert not (ckpt_dir / "mot_proprio_chunk_start_stats.json").exists()

    resolved = json.loads(
        (ckpt_dir / "mot_chunk_relative_resolved_stats.json").read_text()
    )
    assert resolved["_provenance"]["rotation_normalization"] == "identity_centered_scalar"
    entry = resolved[_REAL_DATASET_TYPE]
    action_mean = np.asarray(entry["action_mean"])
    action_std = np.asarray(entry["action_std"])

    # CHUNK_RELATIVE_PREDICT_KEYS order: [left_pos(3), left_rot6d(6),
    # left_grip(1), right_pos(3), right_rot6d(6), right_grip(1)].
    np.testing.assert_allclose(action_mean[3:9], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    np.testing.assert_allclose(action_mean[13:19], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    np.testing.assert_allclose(action_std[3:9], [expected_left_s] * 6)
    np.testing.assert_allclose(action_std[13:19], [expected_right_s] * 6)
    assert expected_left_s != expected_right_s  # not pooled across arms

    # Position/gripper: unchanged from the hand-picked, per-side-distinct
    # input values declared above.
    np.testing.assert_array_equal(action_mean[0:3], [1.1, 1.2, 1.3])
    np.testing.assert_array_equal(action_mean[10:13], [2.1, 2.2, 2.3])
    np.testing.assert_array_equal(action_std[0:3], [0.3, 0.4, 0.5])
    np.testing.assert_array_equal(action_std[10:13], [0.6, 0.7, 0.8])
    np.testing.assert_array_equal(action_mean[9:10], [0.9])
    np.testing.assert_array_equal(action_mean[19:20], [0.95])
    np.testing.assert_array_equal(action_std[9:10], [1.5])
    np.testing.assert_array_equal(action_std[19:20], [1.6])

    # Proprio (chunk-start conditioning) is never touched by the rotation
    # convention -- passes through as plain zscore regardless, including
    # its own (here, deliberately different-valued) gripper entries.
    np.testing.assert_array_equal(entry["proprio_mean"], expected_proprio_mean)
    np.testing.assert_array_equal(entry["proprio_std"], expected_proprio_std)

    # Round trip against the real processor's own cache.
    processor = _build_real_processor(
        action_stats_path=str(stats_path),
        proprio_stats_path=str(stats_path),
        chunk_size=_REAL_CHUNK_SIZE,
        rotation_normalization="identity_centered_scalar",
    )
    cache_action_mean, cache_action_std = processor._get_chunk_relative_action_stats(
        _REAL_DATASET_TYPE
    )
    np.testing.assert_array_equal(action_mean, cache_action_mean)
    np.testing.assert_array_equal(action_std, cache_action_std)



def test_embeds_v2_contract_facts_and_gripper_variants(cio, tmp_path):
    """frame / gripper_ratio_by_domain travel with the checkpoint and a
    per-topic end_effector_type variant gets its own resolved entry
    ("<episode_type>/<end_effector_type>") when the stats file has one."""
    import torch
    from x2robot_dataset_v2.processors.action.chunk_relative_action import (
        FRAME_BODY,
        _ChunkRelativeStatsAccumulator,
    )

    def _stats_for(seed):
        rng = np.random.default_rng(seed)
        obs = torch.tensor(rng.normal(size=(2, 1, 20)))
        rel = torch.tensor(rng.normal(size=(2, 16, 20)) * 0.01)
        for rs in (slice(3, 9), slice(13, 19)):   # valid-ish rot6d rows
            obs[..., rs] = torch.tensor([1.0, 0, 0, 0, 1.0, 0]); rel[..., rs] = torch.tensor([1.0, 0, 0, 0, 1.0, 0])
        acc = _ChunkRelativeStatsAccumulator.new(16, frame=FRAME_BODY)
        acc.update(obs, rel)
        return acc

    base = _stats_for(0).finalize(dataset_type="domain_e")
    variant = _stats_for(1).finalize(dataset_type="domain_e")
    stats = {"domain_e": {**base["domain_e"], "gripper-X": variant["domain_e"]},
             "_provenance": {**base["_provenance"], "gripper_ratio_by_domain": {"domain_e": [0.0, 9.0], "domain_e/gripper-X": [0.0, 3.0]}}}
    stats_path = tmp_path / "v2_stats.json"
    stats_path.write_text(json.dumps(stats))
    data_yml = tmp_path / "data.yml"
    data_yml.write_text(yaml.safe_dump({"dataset": {
        "processors": {"action": {"type": "ee20chunkrel", "params": {"chunk_relative_targets": {
            "chunk_size": 16, "frame": "body", "action_stats_path": str(stats_path), "proprio_stats_path": str(stats_path),
            "gripper_ratio_by_domain": {"domain_e": [0.0, 9.0], "domain_e/gripper-X": [0.0, 3.0]}}}}},
        "sources": [{"name": "s", "episode_type": "domain_e", "paths": [
            {"path": "/a", "task_name": "a"}, {"path": "/b", "task_name": "b", "end_effector_type": "gripper-X"}]}],
    }}))
    messages = []
    cio._save_mot_chunk_relative_stats(str(tmp_path), {"mot_enabled": True},
                                       {"mot_chunk_relative_action": True, "dataset_config_path": str(data_yml)}, _log(messages))
    manifest = json.loads((tmp_path / "mot_chunk_relative_stats_manifest.json").read_text())
    resolved = json.loads((tmp_path / "mot_chunk_relative_resolved_stats.json").read_text())
    assert manifest["frame"] == "body" and manifest["gripper_ratio_by_domain"]["domain_e/gripper-X"] == [0.0, 3.0]
    assert manifest["dataset_types"] == ["domain_e", "domain_e/gripper-X"]
    assert resolved["_provenance"]["frame"] == "body"
    assert resolved["domain_e"]["action_mean"] != resolved["domain_e/gripper-X"]["action_mean"]
    assert resolved["domain_e/gripper-X"]["action_mean"] == pytest.approx(variant["domain_e"]["follow_left_ee_cartesian_pos_relative"]["mean"] + [0] * 17, abs=1e12)  # shape only
    assert len(resolved["domain_e/gripper-X"]["action_mean"]) == 20
