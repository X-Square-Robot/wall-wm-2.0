"""Check that VGA postprocessing expands model translations back to metres."""
import json
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from harrix.common.robot_state_action import RobotStateActionData
from harrix.model_executors.vga_mot.normalizer import (
    COMPANDING_NONE,
    ChunkRelativeActionNormalizer,
    expand_translation,
    load_mot_target_conventions,
    resolve_companding,
)
from harrix.model_executors.vga_mot.contract import VgaMotEngineOutput
from harrix.model_executors.vga_mot.postprocessing import VgaMotOutputPostprocessor

KNEE = 0.010
CONTRACT = {"type": "radial_asinh", "knee_m": KNEE}
POSITION_DIMS = [0, 1, 2, 10, 11, 12]

DOF = {
    "follow_left_ee_cartesian_pos": 3,
    "follow_left_ee_rotation_6D": 6,
    "follow_left_gripper": 1,
    "follow_right_ee_cartesian_pos": 3,
    "follow_right_ee_rotation_6D": 6,
    "follow_right_gripper": 1,
}
OBS_KEYS = tuple(DOF)
PREDICT_KEYS = [
    "follow_left_ee_cartesian_pos_relative",
    "follow_left_ee_rotation_6D_relative",
    "follow_left_gripper",
    "follow_right_ee_cartesian_pos_relative",
    "follow_right_ee_rotation_6D_relative",
    "follow_right_gripper",
]
IDENTITY_6D = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def _context():
    state = RobotStateActionData(
        dof_config=DOF,
        agent_pos_config=DOF,
        predict_action_keys=PREDICT_KEYS,
    )
    pose = ([0.3, 0.2, 0.1], IDENTITY_6D, [1.0],
            [0.3, -0.2, 0.1], IDENTITY_6D, [1.0])
    for key, values in zip(OBS_KEYS, pose, strict=True):
        state.save_state_data_with_key(np.array(values, dtype=np.float32), key)
    return state


def _spec(companding, mean, std, max_delta_m=None):
    return types.SimpleNamespace(
        action_dim=20,
        action_normalizer=ChunkRelativeActionNormalizer(mean, std),
        proprio_normalizer=None,
        translation_companding=companding,
        max_delta_m=max_delta_m,
        action_target_space="chunk_relative",
        frame="world",
        gripper_ratio=None,
        predict_action_keys=PREDICT_KEYS,
        obs_action_keys=OBS_KEYS,
    )


def _decode(companding, normalized, max_delta_m=None):
    """Decode one model action chunk with the checkpoint statistics."""
    mean = np.zeros(20, np.float32)
    std = np.full(20, 0.04, np.float32)
    mean[3:9] = mean[13:19] = 0.0
    std[3:9] = std[13:19] = 0.25
    mean[9] = mean[19] = 0.5
    std[9] = std[19] = 0.5
    context = _context()
    anchor = np.asarray(context.get_agent_pos(OBS_KEYS, strict=True), np.float32).reshape(1, -1)
    post = VgaMotOutputPostprocessor(_spec(companding, mean, std, max_delta_m))
    out = VgaMotEngineOutput(
        normalized_actions=torch.as_tensor(normalized, dtype=torch.float32)[None],
        anchor=torch.as_tensor(anchor),
    )
    return post.decode_batch(out, [context])[0]


def _model_action(*args, **kw):
    return _decode(*args, **kw).model_action


def _one_step(pos_left):
    row = np.zeros((1, 20), np.float32)
    row[0, 0:3] = pos_left
    row[0, 3:9] = IDENTITY_6D
    row[0, 13:19] = IDENTITY_6D
    row[0, 9] = row[0, 19] = 1.0     # normalized gripper 1.0 -> raw 1.0 under (0.5, 0.5)
    return row


def test_the_postprocessor_expands_a_companded_delta_back_to_real_metres():
    # normalized 0.5 -> companded 0.020 m -> real 0.01*sinh(2) = 36.3 mm
    normalized = _one_step([0.5, 0.0, 0.0])
    companded = _model_action({"type": COMPANDING_NONE}, normalized)
    expanded = _model_action(CONTRACT, normalized)
    assert abs(float(companded[0, 0]) - 0.020) < 1e-6
    assert abs(float(expanded[0, 0]) - 0.010 * np.sinh(2.0)) < 1e-6
    assert float(expanded[0, 0]) > 1.8 * float(companded[0, 0]), "the inverse did nothing"


def test_a_small_step_is_essentially_unchanged_by_the_inverse():
    # Below the knee the map is linear to second order: sinh(r/a)*a/r = 1 + (r/a)^2/6,
    # so a 1 mm step (r/a = 0.1) moves by 0.17%, under 2 micrometres. This is the
    # regime the arm spends most of its time in, and the one a single linear scale
    # was starving of gradient.
    normalized = _one_step([0.025, 0.0, 0.0])     # a companded 1 mm
    expanded = float(_model_action(CONTRACT, normalized)[0, 0])
    assert abs(expanded - 0.001) < 2e-6
    assert abs(expanded / 0.001 - (1.0 + 0.1 ** 2 / 6.0)) < 1e-5


def test_the_inverse_keeps_the_direction_and_leaves_rotation_and_gripper_alone():
    normalized = _one_step([0.3, 0.4, 0.0])
    plain = _model_action({"type": COMPANDING_NONE}, normalized)
    expanded = _model_action(CONTRACT, normalized)
    cos = float(
        np.dot(expanded[0, :3], plain[0, :3])
        / (np.linalg.norm(expanded[0, :3]) * np.linalg.norm(plain[0, :3]))
    )
    assert abs(cos - 1.0) < 1e-6
    np.testing.assert_allclose(expanded[0, 3:9], plain[0, 3:9], atol=1e-7)
    np.testing.assert_allclose(expanded[0, 9], plain[0, 9], atol=1e-7)
    np.testing.assert_allclose(expanded[0, 13:20], plain[0, 13:20], atol=1e-7)


def test_a_checkpoint_that_declares_no_companding_decodes_unchanged():
    normalized = _one_step([0.5, 0.0, 0.0])
    for contract in (None, {"type": "none"}, "none"):
        np.testing.assert_allclose(
            _model_action(contract, normalized), _model_action({"type": COMPANDING_NONE}, normalized)
        )


def test_an_unimplementable_contract_is_refused_rather_than_ignored():
    with pytest.raises(ValueError, match="unknown translation_companding"):
        resolve_companding({"type": "sqrt"})
    with pytest.raises(ValueError, match="knee_m must be > 0"):
        resolve_companding({"type": "radial_asinh", "knee_m": 0})


def test_the_contract_is_read_off_a_checkpoint_and_defaults_to_none(tmp_path):
    (tmp_path / "mot_chunk_relative_stats_manifest.json").write_text(
        json.dumps({"resolved_stats_file": "resolved.json"})
    )
    (tmp_path / "resolved.json").write_text(
        json.dumps({"_provenance": {"frame": "world", "translation_companding": CONTRACT}})
    )
    assert load_mot_target_conventions(str(tmp_path)).translation_companding == CONTRACT

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "mot_chunk_relative_stats_manifest.json").write_text(
        json.dumps({"resolved_stats_file": "resolved.json"})
    )
    (legacy / "resolved.json").write_text(json.dumps({"_provenance": {"frame": "world"}}))
    assert load_mot_target_conventions(str(legacy)).translation_companding == {
        "type": COMPANDING_NONE
    }


def test_companding_on_an_absolute_target_is_refused():
    with pytest.raises(ValueError, match="chunk-relative"):
        load_mot_target_conventions(
            None,
            external_stats_path=str(_write_absolute_stats()),
        )


def _write_absolute_stats():
    import tempfile

    path = Path(tempfile.mkdtemp()) / "stats.json"
    path.write_text(
        json.dumps(
            {"_provenance": {"target_space": "absolute", "translation_companding": CONTRACT}}
        )
    )
    return path


def test_expand_translation_only_touches_the_two_position_blocks():
    x = torch.randn(3, 16, 20, dtype=torch.float64) * 0.01
    out, clamped = expand_translation(x, CONTRACT)
    other = [d for d in range(20) if d not in POSITION_DIMS]
    assert clamped == 0
    assert torch.equal(out[..., other], x[..., other])
    assert not torch.equal(out[..., POSITION_DIMS], x[..., POSITION_DIMS])


def test_an_out_of_distribution_prediction_is_clamped_and_reported():
    """normalized 5.0 -> companded 0.2 m -> 2.4e6 m through the sinh. Finite, so the
    NaN check does not see it; the recipe's own max_delta_m does."""
    normalized = _one_step([5.0, 0.0, 0.0])
    runaway = _model_action(CONTRACT, normalized)
    assert float(runaway[0, 0]) > 1e5
    served = _decode(CONTRACT, normalized, max_delta_m=1.0)
    assert abs(float(served.model_action[0, 0]) - 1.0) < 1e-6
    assert served.debug["diagnostic_companding_clamped_steps"] == 1


def test_an_in_distribution_chunk_reports_no_clamping():
    served = _decode(CONTRACT, _one_step([0.5, 0.0, 0.0]), max_delta_m=1.0)
    assert served.debug["diagnostic_companding_clamped_steps"] == 0


def _checkpoint_with_gripper_table(tmp_path, table):
    (tmp_path / "mot_chunk_relative_stats_manifest.json").write_text(
        json.dumps({"resolved_stats_file": "resolved.json"})
    )
    (tmp_path / "resolved.json").write_text(
        json.dumps({"_provenance": {"frame": "world", "gripper_ratio_by_domain": table}})
    )
    return str(tmp_path)


def _stats_file(tmp_path, table):
    path = tmp_path / "deployment_stats.json"
    path.write_text(json.dumps({"_provenance": {"gripper_ratio_by_domain": table}}))
    return str(path)


def test_a_robot_the_checkpoint_never_saw_brings_its_own_gripper_mapping(tmp_path):
    """The checkpoint stores the domains it trained on; the mapping of a served-only
    robot is a deployment fact (how ITS raw units become the [0, 1] opening)."""
    ckpt = _checkpoint_with_gripper_table(tmp_path, {"domain_x": [0.0, 4.0]})
    alone = load_mot_target_conventions(ckpt)
    with pytest.raises(KeyError, match="gripper_domain"):
        alone.gripper_range("robotwin_arx5")
    deployed = load_mot_target_conventions(
        ckpt,
        external_stats_path=_stats_file(
            tmp_path, {"robotwin_arx5": [0.0, 1.0], "domain_x": [0.0, 4.0]}
        ),
    )
    assert deployed.gripper_range("robotwin_arx5") == (0.0, 1.0)
    assert deployed.gripper_range("domain_x") == (0.0, 4.0)


def test_the_deployment_cannot_overrule_a_domain_the_checkpoint_trained_on(tmp_path):
    ckpt = _checkpoint_with_gripper_table(tmp_path, {"domain_x": [0.0, 4.0]})
    with pytest.raises(ValueError, match="checkpoint's own table wins"):
        load_mot_target_conventions(
            ckpt, external_stats_path=_stats_file(tmp_path, {"domain_x": [0.0, 5.0]})
        )


def test_a_raw_unit_checkpoint_is_not_given_a_ratio_mapping_at_serving(tmp_path):
    """No table in the checkpoint = it trained on raw gripper units; a deployment cannot
    introduce a [0, 1] mapping the model never learned."""
    ckpt = _checkpoint_with_gripper_table(tmp_path, None)
    deployed = load_mot_target_conventions(
        ckpt, external_stats_path=_stats_file(tmp_path, {"robotwin_arx5": [0.0, 1.0]})
    )
    assert deployed.gripper_ratio_by_domain is None
    assert deployed.gripper_range("robotwin_arx5") is None
