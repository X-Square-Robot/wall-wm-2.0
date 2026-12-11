import numpy as np

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.processors.action.action_processor import ActionProcessor


def processor(byte_limit=128, entries=2):
    p = ActionProcessor()
    p._action_cache_max_bytes = byte_limit
    p._action_cache_max_entries = entries
    return p


def test_lru_hit_and_metadata_eviction():
    p = processor()
    data = {'x': np.zeros(8)}
    p._cache_actions('a', data, {'storage': 'test'})
    p._cache_actions('b', data, {'storage': 'test'})
    p._load_actions(Episode(path='a', episode_type='domain_x', length=1, num_frames=1, st_frame=0, ed_frame=1))
    p._cache_actions('c', data, {'storage': 'test'})
    assert list(p._action_cache) == ['a', 'c']
    assert set(p._action_io_info_cache) == {'a', 'c'}
    assert p._action_cache_bytes == 128


def test_bytes_not_just_entries():
    p = processor(byte_limit=100, entries=100)
    for i in range(100):
        p._cache_actions(str(i), {'x': np.zeros(8)})
    assert len(p._action_cache) == 1
    assert p._action_cache_bytes == 64


def test_oversized_and_disabled_not_retained():
    for p in (processor(0), processor(32), processor(entries=0)):
        p._cache_actions('a', {'x': np.zeros(8)}, {'storage': 'test'})
        assert not p._action_cache
        assert not p._action_io_info_cache
        assert p._action_cache_bytes == 0


def test_views_charge_backing_array_once():
    p = processor(byte_limit=800)
    base = np.zeros(100)
    p._cache_actions('a', {'x': base[:1], 'y': base[1:2]})
    assert p._action_cache_bytes == 800
    p._cache_actions('b', {'x': np.zeros(1)})
    assert list(p._action_cache) == ['b']


def test_object_array_not_cached():
    p = processor()
    p._cache_actions('a', {'x': np.array([{'large': 'payload'}], dtype=object)})
    assert not p._action_cache


def test_reload_after_eviction_same_arrays(monkeypatch):
    p = processor(entries=1)
    p._find_action_json = lambda ep: ep.path + '.json'
    p._load_actions_from_sidecar = lambda *args: None
    calls = []
    def load(ep, path):
        calls.append(ep.path)
        return {'x': np.arange(8)}
    monkeypatch.setattr(p, '_load_actions_from_json', load)
    a = Episode(path='a', episode_type='domain_x', length=1, num_frames=1, st_frame=0, ed_frame=1)
    b = Episode(path='b', episode_type='domain_x', length=1, num_frames=1, st_frame=0, ed_frame=1)
    first, _ = p._load_actions(a)
    p._load_actions(b)
    second, _ = p._load_actions(a)
    np.testing.assert_array_equal(first['x'], second['x'])
    assert calls == ['a', 'b', 'a']


def test_master_targets_cache_budget_and_reload(monkeypatch):
    from types import SimpleNamespace
    from x2robot_dataset_v2.processors.action.master_follower import MasterFollowerStreams
    cfg = dict(episode_types=['domain_e'], master_key_mapping={'pos': 'master_pos'},
               position_pairs={'left': ['pos', 'obs']})
    router = MasterFollowerStreams(cfg, ['pos'], ['obs'])
    router._max_bytes = 4096
    router._max_entries = 2
    values = np.arange(300, dtype=float).reshape(100, 3) / 1000
    calls = []
    def resolve(name):
        def load(mapping):
            calls.append(name)
            return {'pos': values.copy()}, name + '.json'
        return router.resolve(SimpleNamespace(path=name, episode_type='domain_e'),
                              {}, {'obs': values}, load)
    first = resolve('a')
    resolve('a')
    resolve('b')
    second = resolve('a')
    assert calls == ['a', 'b', 'a']
    np.testing.assert_array_equal(first[0]['pos'], second[0]['pos'])
    assert first[1] == second[1]
    assert router._episode_bytes == 2400
    assert len(router._episodes) == 1
    router._max_bytes = 0
    resolve('c')
    assert 'c' not in router._episodes


def test_master_cache_counts_backing_and_bounds_metadata():
    from x2robot_dataset_v2.processors.action.master_follower import MasterFollowerStreams
    cfg = dict(episode_types=['domain_e'], master_key_mapping={'pos': 'master_pos'},
               position_pairs={'left': ['pos', 'obs']})
    router = MasterFollowerStreams(cfg, ['pos'], ['obs'])
    router._max_bytes = 800
    router._max_entries = 2
    base = np.zeros(100)
    router._cache_episode('a', ({'x': base[:1], 'y': base[1:2]}, {'lag': 0}))
    assert router._episode_bytes == 800
    for i in range(100):
        router._cache_episode(str(i), ({'x': np.zeros(1)}, {'lag': 0}))
    assert len(router._episodes) == len(router._episode_sizes) == 2
    assert router._episode_bytes == 16
    router._cache_episode('oversized', ({'x': np.zeros(101)}, {}))
    router._cache_episode('object', ({'x': np.array([{}], dtype=object)}, {}))
    assert list(router._episodes) == ['98', '99']
