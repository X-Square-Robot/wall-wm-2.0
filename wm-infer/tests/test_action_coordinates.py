import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wm_infer import create_pipeline
from wm_infer.models.vga import pipeline
from wm_infer.models.vga.conventions import compose_world_rotation
from wm_infer.models.vga.processing import Processor
from wm_infer.models.vga.statistics import ZScoreNormalizer


def test_world_rotation_matches_the_checkpoint_decoder_rounding():
    delta = np.array(
        [[0.78869, 0.16513, -0.251, 0.274, 1.191, 0.107]], dtype=np.float32
    )
    anchor = np.array(
        [
            0.987605134433,
            0.14802932024,
            -0.0519336741,
            -0.121349018,
            0.9036925741,
            0.411127208,
        ]
    )
    result = compose_world_rotation(delta, anchor).astype(np.float32)
    # Original decoded single-precision row, stored as its exact float32 bit pattern.
    expected = np.array(
        [[1063148070, 1054756414, 3195315233, 3194066523, 1061496192, 1058620054]],
        np.uint32,
    )
    np.testing.assert_array_equal(result.view(np.uint32), expected)


def test_network_proprio_and_world_anchor_keep_their_respective_precision():
    normalizer = ZScoreNormalizer(np.zeros(20), np.ones(20))
    proc = Processor(SimpleNamespace(), normalizer, normalizer, None, "top_320x384")
    arm = np.array([0.3000000123, 0.2, 0.1, 1, 0, 0, 0, 1, 0, 2.1], dtype=np.float64)
    state = np.tile(arm, 2)
    anchor, network = proc.proprio(state)
    assert anchor.dtype == np.float64 and anchor[0] == 0.3000000123
    assert network.dtype == torch.float32 and float(network[0, 0]) != anchor[0]


@pytest.mark.parametrize("recipe", ["vga/teacher", "vga/rcm"])
@pytest.mark.parametrize("model_space", ["chunk_relative", "absolute", None])
def test_checkpoint_action_target_space(tmp_path, monkeypatch, recipe, model_space):
    cfg = {} if model_space is None else {"mot_action_target_space": model_space}
    models = SimpleNamespace(cfg=cfg, runtime=None, planner=None)
    monkeypatch.setattr(pipeline, "load_models", lambda _: models)
    manifest = {"chunk_size": 32, "dataset_types": ["domain_a"], "resolved_stats_file": "stats.json"}
    (tmp_path / "mot_chunk_relative_stats_manifest.json").write_text(json.dumps(manifest))
    vectors = dict(action_mean=[0] * 20, action_std=[1] * 20, proprio_mean=[0] * 20, proprio_std=[1] * 20)

    def load(stats_space):
        stats = {"_provenance": {"target_space": stats_space}, "domain_a": vectors}
        (tmp_path / "stats.json").write_text(json.dumps(stats))
        return create_pipeline(recipe, weights=tmp_path)

    expected = model_space or "chunk_relative"
    with load(expected) as pipe:
        assert pipe.processor.stats.target_space == expected
    other = "absolute" if expected == "chunk_relative" else "chunk_relative"
    with pytest.raises(ValueError, match=rf"model\.mot_action_target_space={expected!r}.*stats\.target_space={other!r}"):
        load(other)


def test_normalization_profile_selects_state_action_and_gripper(tmp_path):
    ranges = {"short": [0, 2], "long": [0, 4]}
    stats = {"_provenance": {"target_space": "absolute", "gripper_ratio_by_domain": ranges}}
    for name, (_, span) in ranges.items():
        stats[name] = dict(action_mean=[0] * 20, action_std=[span] * 20,
                           proprio_mean=[span] * 20, proprio_std=[1] * 20)
    (tmp_path / "stats.json").write_text(json.dumps(stats))
    path = tmp_path / "mot_chunk_relative_stats_manifest.json"
    manifest = dict(chunk_size=32, dataset_types=list(ranges), resolved_stats_file="stats.json")
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="--dataset-type"):
        Processor.load(tmp_path, None, "top_320x384")
    path.write_text(json.dumps(dict(manifest, default_dataset_type="missing")))
    with pytest.raises(ValueError, match="default_dataset_type.*missing"):
        Processor.load(tmp_path, None, "top_320x384")
    path.write_text(json.dumps(dict(manifest, default_dataset_type="long")))
    state = np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 1], 2)
    prediction = torch.full((1, 32, 20), 0.25)
    for name, span in ((None, 4), ("long", 4), ("short", 2)):
        processor = Processor.load(tmp_path, name, "top_320x384")
        _, encoded = processor.proprio(state)
        assert encoded[0, [0, 9]].tolist() == [-span, 1 / span - span]
        action = processor.decode(prediction, state)["action"]
        np.testing.assert_array_equal(action[0, [0, 9]], [0.25 * span, 0.25 * span**2])
    with pytest.raises(KeyError, match="missing"):
        Processor.load(tmp_path, "missing", "top_320x384")
