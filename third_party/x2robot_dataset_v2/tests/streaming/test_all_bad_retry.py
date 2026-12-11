from queue import Queue
from types import SimpleNamespace
import threading
import pytest
from x2robot_dataset_v2.streaming import dataset as module


def iterator(monkeypatch, results, policy='synchronized_skip', limit=2):
    outcomes = iter(results)
    monkeypatch.setattr(module, 'materialize_batch', lambda *a, **kw: next(outcomes))
    monkeypatch.setattr(module.torch.utils.data, 'get_worker_info', lambda: object())
    queue = Queue()
    for _ in results:
        queue.put(SimpleNamespace(samples=[SimpleNamespace(ep_idx=1)]))
    fake = SimpleNamespace(_feeder=object(), _stop=threading.Event(), _desc_q=queue,
                           _conveyor=None,
                           _credit_q=Queue(), _run_seed=0,
                           _bad_sample_all_bad_batch_policy=policy,
                           _bad_sample_max_retries=limit, collate_fn=lambda x: x)
    return module.X2RobotStreamingDataset.__iter__(fake)


def test_retries_and_resets_after_good_batch(monkeypatch):
    it = iterator(monkeypatch, [None, None, ['a'], None, None, ['b']])
    assert next(it) == ['a']
    assert next(it) == ['b']


def test_budget_emits_skip_and_recovers_without_invalid_training_data(monkeypatch):
    it = iterator(monkeypatch, [None, None, None, ['valid'], None, None, None])
    marker = next(it)
    assert marker[module.ALL_BAD_BATCH_KEY] is True
    assert marker['_streaming_bad_batches'] == 3
    assert marker['_bad_sample_count'] == 1
    assert next(it) == ['valid']
    assert next(it)[module.ALL_BAD_BATCH_KEY] is True


def test_raise_policy_unchanged(monkeypatch):
    with pytest.raises(RuntimeError, match='consecutive=1'):
        next(iterator(monkeypatch, [None], policy='raise'))


def test_expired_descriptor_does_not_reset_failure_streak(monkeypatch):
    marker = next(iterator(monkeypatch, [None, [], None, None]))
    assert marker['_streaming_bad_batches'] == 3


def test_production_retry_limit_16_survives_long_bad_streak(monkeypatch):
    it = iterator(monkeypatch, [None] * 40 + [['valid']], limit=16)
    assert next(it)['_streaming_bad_batches'] == 17
    assert next(it)['_streaming_bad_batches'] == 17
    assert next(it) == ['valid']


def test_zero_retry_budget_emits_immediate_skip(monkeypatch):
    it = iterator(monkeypatch, [None, ['valid']], limit=0)
    assert next(it)[module.ALL_BAD_BATCH_KEY] is True
    assert next(it) == ['valid']
