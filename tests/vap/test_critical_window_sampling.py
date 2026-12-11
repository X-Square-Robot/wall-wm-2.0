"""CPU-only tests; importing the sampling algorithm does not require CUDA."""
import copy
import importlib.util
import random
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "wall_x/data/backends/x2robot_v2/critical_window_sampling.py"
load_spec = importlib.util.spec_from_file_location("critical_sampling_test_module", MODULE)
m = importlib.util.module_from_spec(load_spec)
sys.modules[load_spec.name] = m
load_spec.loader.exec_module(m)


def config():
    import yaml
    data = yaml.safe_load((ROOT / "tests/fixtures/vap/robodojo_ee_v3_full_data.yml").read_text())
    model = dict(model_type="vap", num_interleave_chunks=2,
                 action_steps_per_chunk=32, video_frames_per_chunk=16)
    return data, model


def commands(n=500):
    value = np.ones((n, 2))
    value[140:160, 0] = np.linspace(1, 0.3, 20)
    value[160:300, 0] = 0.3
    value[300:320, 0] = np.linspace(0.3, 1, 20)
    value[200:220, 1] = np.linspace(1, 0.4, 20)
    value[220:400, 1] = 0.4
    value[400:420, 1] = np.linspace(0.4, 1, 20)
    return value


@pytest.mark.parametrize("video_frames,interval", [(16, 2), (8, 4)])
def test_same_raw_window_contract_accepts_both_video_densities(video_frames, interval):
    data, model = config()
    model["video_frames_per_chunk"] = video_frames
    data["dataset"]["window"].update(future_length=2 * video_frames,
                                       future_interval=interval)
    spec = m.CriticalWindowConfig(enabled=True)
    m.validate_contract(data, model, spec)
    # Never accept mismatched model/data geometry just to bypass the guard.
    data["dataset"]["window"]["future_interval"] = 1
    with pytest.raises(ValueError, match="future_interval"):
        m.validate_contract(data, model, spec)


def test_transition_detection_rejects_noise_spikes_and_boundary_events():
    spec = m.CriticalWindowConfig(enabled=True)
    core = m.transition_core(commands(), spec)
    assert core[145:155].all() and core[305:315].all()
    assert not core[:135].any() and not core[165:195].any()
    x = np.ones((100, 2))
    x[40, 0] = 0.0
    x[:, 1] += np.random.default_rng(7).uniform(-0.001, 0, 100)
    assert not m.transition_core(x, spec).any()
    with pytest.raises(ValueError, match="fractions"):
        m.transition_core(commands() * 100, spec)
    with pytest.raises(ValueError, match="finite"):
        m.transition_core(np.full((10, 2), np.nan), spec)


@pytest.mark.parametrize("prefix", [8, 24, 32])
def test_density_and_both_chunk_exposures(prefix):
    spec = m.CriticalWindowConfig(enabled=True, protected_prefix=prefix)
    core = m.transition_core(commands(), spec)
    plan = m.make_window_plan(core, anchor_start=0, anchor_count=500, spec=spec)
    assert plan.rho > 0
    assert plan.eligible_count == 436  # t+64 video frame must exist
    q = np.diff(np.r_[0, plan.score_cdf])
    density = (1-plan.rho) + plan.rho*q*len(q)
    assert density.min() >= 0.7 - 1e-12
    assert density.max() <= 2 + 1e-12
    assert density.mean() == pytest.approx(1)
    for name in ("a0", "a1", "a0_prefix", "a1_prefix"):
        assert plan.audit[name]["after"] >= plan.audit[name]["before"] - 1e-12
    # Padded starts retain their individual probability, rather than being
    # folded into a differently weighted tail stratum.
    for index in range(plan.eligible_count, 500):
        assert plan.choose(index, random.Random(index)) == index


def test_sampling_empirically_matches_capped_mixture():
    spec = m.CriticalWindowConfig(enabled=True)
    core = m.transition_core(commands(), spec)
    plan = m.make_window_plan(core, anchor_start=0, anchor_count=500, spec=spec)
    rng = random.Random(87)
    drawn = np.array([plan.choose(rng.randrange(500), rng) for _ in range(150000)])
    csum = np.r_[0, np.cumsum(core)]
    bins = [(0, 100), (100, 200), (200, 300), (300, 436), (436, 500)]
    prob = np.ones(500) / 500
    n = plan.eligible_count
    prob[:n] *= (1-plan.rho) + plan.rho*np.diff(np.r_[0, plan.score_cdf])*n
    for lo, hi in bins:
        assert np.mean((drawn >= lo) & (drawn < hi)) == pytest.approx(prob[lo:hi].sum(), abs=.006)


def test_no_event_short_and_disabled_are_identities():
    for spec in (m.CriticalWindowConfig(), m.CriticalWindowConfig(enabled=True, mixture=0),
                 m.CriticalWindowConfig(enabled=True, max_density_ratio=1)):
        plan = m.make_window_plan(np.ones(100, bool), anchor_start=0, anchor_count=100, spec=spec)
        rng = random.Random(17)
        before = rng.getstate()
        assert [plan.choose(i, rng) for i in range(100)] == list(range(100))
        assert rng.getstate() == before
    for n in (0, 20, 64, 200):
        plan = m.make_window_plan(np.zeros(n, bool), anchor_start=0, anchor_count=n,
                                  spec=m.CriticalWindowConfig(enabled=True))
        assert plan.rho == 0


def test_guard_rejects_a1_only_gain_that_hurts_a0():
    spec = m.CriticalWindowConfig(enabled=True)
    rng = np.random.default_rng(1)
    found = False
    for _ in range(200):
        core = np.zeros(110, bool)
        lo = int(rng.integers(5, 95))
        core[lo:lo+10] = True
        plan = m.make_window_plan(core, anchor_start=0, anchor_count=110, spec=spec)
        if plan.audit["reason"] == "protected_chunk_or_prefix":
            assert plan.rho == 0
            found = True
            break
    assert found


def test_lru_has_entry_and_byte_limits():
    spec = m.CriticalWindowConfig(enabled=True, cache_max_entries=2, cache_max_bytes=40)
    cache = m.PlanCache(spec)
    def make():
        return m.WindowPlan(3, .1, np.ones(3), {})
    first = cache.get_or_build("a", make)
    assert cache.get_or_build("a", lambda: pytest.fail("cache miss")) is first
    cache.get_or_build("b", make)
    assert list(cache.plans) == ["b"] and cache.bytes == 24
    cache.get_or_build("big", lambda: m.WindowPlan(10, .1, np.ones(10), {}))
    assert "big" not in cache.plans and cache.bytes <= 40


class ActionProcessor:
    action_horizon, relative_action_chunk_size, prediction_start_offset = 64, 32, 0
    trunc_action_with_instruction = False
    def __init__(self):
        self.loads = 0
    def _load_actions(self, episode):
        self.loads += 1
        x = commands()
        return dict(master_left_gripper=x[:, 0:1], master_right_gripper=x[:, 1:2]), None


def fixture(spec=None):
    spec = spec or m.CriticalWindowConfig(enabled=True)
    action = ActionProcessor()
    epoch = SimpleNamespace(value=0)
    processor = m.CriticalWindowProcessor(action, spec, epoch, m.PlanCache(spec))
    episode = SimpleNamespace(path="/not-read-by-fake-action", st_frame=0, ed_frame=500,
                              iter_st=0, num_frames=500, no_static_frames=None, event_bounds=None)
    data = dict(_episode=episode, _frame_local_idx=120, _tagged_idx=120,
                _is_train=True, _rng=random.Random(10))
    return processor, data, action, epoch


def test_processor_determinism_epoch_and_rng_isolation():
    processor, data, action, epoch = fixture()
    before = data["_rng"].getstate()
    def sample(i):
        return processor(dict(data, _tagged_idx=i, _frame_local_idx=i))["_frame_local_idx"]
    first = [sample(i) for i in range(400)]
    assert first == [sample(i) for i in range(400)]
    assert first != list(range(400))
    assert action.loads == 1
    assert data["_rng"].getstate() == before
    epoch.value = 1
    assert first != [sample(i) for i in range(400)]
    assert action.loads == 1


def test_processor_off_val_zero_and_padding_do_not_read_or_change_anything():
    for spec in (m.CriticalWindowConfig(), m.CriticalWindowConfig(enabled=True, mixture=0)):
        processor, data, action, _ = fixture(spec)
        assert processor(data) is data and "_critical_window_audit" not in data
        assert action.loads == 0
    processor, data, action, _ = fixture()
    for overrides in (dict(_is_train=False), dict(_frame_local_idx=450)):
        item = dict(data, **overrides)
        assert processor(item) is item and "_critical_window_audit" not in item
        assert action.loads == 0


def test_missing_gripper_is_error_not_silent_uniform():
    processor, data, action, _ = fixture()
    action._load_actions = lambda _: ({}, None)
    with pytest.raises(ValueError, match="missing"):
        processor(data)


def test_nonzero_episode_and_trainable_anchor_offsets():
    spec = m.CriticalWindowConfig(enabled=True)
    core = m.transition_core(commands(), spec)
    plan = m.make_window_plan(core[20:450], anchor_start=10, anchor_count=350, spec=spec)
    assert plan.eligible_count == 350
    assert all(0 <= plan.choose(i, random.Random(i)) < 350 for i in range(350))


def test_contract_rejects_non_paired_subcap_and_unsupported_sampling():
    data, model = config()
    spec = m.CriticalWindowConfig(enabled=True)
    m.validate_contract(data, model, spec)
    for modify in (
        lambda d, c: d["dataset"]["window"].update(action_horizon=128),
        lambda d, c: d["dataset"].update(filters=[{"type": "event_clip"}]),
        lambda d, c: d["dataset"]["sampler"].update(type="episode_random_window"),
        lambda d, c: c.update(action_steps_per_chunk=64),
        lambda d, c: c.update(training_mode="video_only"),
        lambda d, c: d["dataset"]["processors"]["action"]["params"].update(prediction_start_offset=1),
    ):
        changed, changed_model = copy.deepcopy(data), dict(model)
        modify(changed, changed_model)
        with pytest.raises(ValueError):
            m.validate_contract(changed, changed_model, spec)
    m.validate_contract({}, {}, m.CriticalWindowConfig())


def test_hook_precedes_memory_vision_text_action():
    data, model = config()
    data[m.CONFIG_KEY] = m.CriticalWindowConfig(enabled=True).to_dict()
    action = ActionProcessor()
    local = {}
    source = SimpleNamespace(resolve_processor=lambda name, default: local.get(name, default),
                             set_processor=lambda name, value: local.update({name: value}))
    dataset = SimpleNamespace(is_train=True, _pipeline_order=("episode_first_obs", "vision", "text", "action"),
                              _processors={"action": action}, sources=[source], _epoch=3)
    m.attach_critical_window_processor(dataset, data, model)
    assert dataset._pipeline_order == (m.PROCESSOR_KEY, "episode_first_obs", "vision", "text", "action")
    assert dataset._vap_critical_window_epoch.value == 3
    with pytest.raises(RuntimeError, match="twice"):
        m.attach_critical_window_processor(dataset, data, model)


@pytest.mark.parametrize("kwargs", [dict(enabled="false"), dict(mixture=float("nan")),
    dict(mixture=1.1), dict(max_density_ratio=.9), dict(protected_prefix=33),
    dict(chunk_size=64), dict(cache_max_bytes=0), dict(seed=1.1)])
def test_invalid_settings_fail(kwargs):
    with pytest.raises(ValueError):
        m.CriticalWindowConfig(**kwargs)
