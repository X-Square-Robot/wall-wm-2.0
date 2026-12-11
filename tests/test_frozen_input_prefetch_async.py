"""Host-thread pipeline ordering/lifecycle, independent of GPU availability."""
import contextlib
import threading
import pytest
import torch
from wall_x.trainer.fsdp_trainer import frozen_input_prefetch as mod


@pytest.fixture
def fake_cuda(monkeypatch):
    class Event:
        def record(self, *args): pass
        def synchronize(self): pass
    class Stream:
        def wait_event(self, event): pass
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'Stream', lambda **kwargs: Stream())
    monkeypatch.setattr(torch.cuda, 'Event', Event)
    monkeypatch.setattr(torch.cuda, 'stream', lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, 'device', lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda device: Stream())
    monkeypatch.setattr(mod, 'move_batch_to_device', lambda batch, *args, **kwargs: dict(batch))


def test_second_encode_does_not_block_first_batch_and_close_joins(fake_cuda):
    entered, release = threading.Event(), threading.Event()
    caller = threading.get_ident()
    prepared_threads, encoded_threads = [], []
    def prepare(batch):
        prepared_threads.append(threading.get_ident())
        return batch
    def encode(batch):
        encoded_threads.append(threading.get_ident())
        assert not torch.is_grad_enabled()
        if batch['index'] == 1:
            entered.set()
            assert release.wait(5)
        return {'value': batch['index'] * 3}
    loader = mod.FrozenInputPrefetcher([{'index': i} for i in range(3)], device='cuda:0', encode_fn=encode, prepare_fn=prepare, asynchronous=True)
    try:
        first = next(loader)
        assert first[mod.PREFETCHED_INPUTS_KEY]['value'] == 0
        assert entered.wait(5)
        # If next() had called encode synchronously, the above could not return.
        release.set()
        assert [x['index'] for x in loader] == [1, 2]
        assert prepared_threads == [caller] * 3
        assert all(x != caller for x in encoded_threads)
    finally:
        release.set()
        loader.close()
    assert loader._executor._shutdown
    with pytest.raises(StopIteration): next(loader)


def test_worker_exception_is_propagated_and_shutdown(fake_cuda):
    def encode(batch):
        if batch['index'] == 1: raise ValueError('bad frozen batch')
        return {}
    loader = mod.FrozenInputPrefetcher([{'index': 0}, {'index': 1}], device='cuda:0', encode_fn=encode, asynchronous=True)
    next(loader)
    with pytest.raises(ValueError, match='bad frozen batch'): next(loader)
    with pytest.raises(ValueError, match='bad frozen batch'): loader.close()
    assert loader._executor._shutdown
    loader.close()


def test_empty_loader_and_early_close(fake_cuda):
    loader = mod.FrozenInputPrefetcher([], device='cuda:0', encode_fn=lambda x: {}, asynchronous=True)
    assert list(loader) == []
    loader.close()
    loader = mod.FrozenInputPrefetcher([{'index': i} for i in range(10)], device='cuda:0', encode_fn=lambda x: {}, asynchronous=True)
    next(loader)
    loader.close()
    assert loader.num_prefetched == 2


def test_deferred_encode_preserves_prepare_order_and_quiesces(fake_cuda):
    prepared, encoded = [], []
    def prepare(batch):
        prepared.append(batch['index'])
        return batch
    def encode(batch):
        encoded.append(batch['index'])
        return {'value': batch['index']}
    loader = mod.FrozenInputPrefetcher(
        [{'index': i} for i in range(4)], device='cuda:0',
        encode_fn=encode, prepare_fn=prepare, asynchronous=True,
        defer_until_backward=True,
    )
    try:
        assert next(loader)['index'] == 0
        assert prepared == [0, 1]
        assert encoded == [0]  # next mask is prepared, next encoding not submitted
        loader.start_encoding()
        loader.synchronize()
        assert encoded == [0, 1]
        assert next(loader)['index'] == 1
        assert prepared == [0, 1, 2]
        # Preview/save must also handle encoding that has not been submitted.
        loader.synchronize()
        assert encoded == [0, 1, 2]
        assert next(loader)['index'] == 2
    finally:
        loader.close()
    assert encoded == [0, 1, 2, 3]
    assert loader._queued is None and loader._executor._shutdown


def test_deferred_iterator_without_explicit_start_and_invalid_mode(fake_cuda):
    loader = mod.FrozenInputPrefetcher(
        [{'index': i} for i in range(3)], device='cuda:0',
        encode_fn=lambda x: {}, asynchronous=True, defer_until_backward=True,
    )
    assert [x['index'] for x in loader] == [0, 1, 2]
    assert loader._executor._shutdown
    with pytest.raises(ValueError, match='asynchronous=True'):
        mod.FrozenInputPrefetcher([], device='cuda:0', encode_fn=lambda x: {}, defer_until_backward=True)


@pytest.mark.parametrize('asynchronous,deferred', [(False, False), (True, False), (True, True)])
def test_all_bad_markers_bypass_prepare_and_encode_and_recover(fake_cuda, asynchronous, deferred):
    marker = {'_x2robot_all_bad_batch': True, '_bad_sample_count': 1}
    prepared, encoded = [], []
    def prepare(batch):
        prepared.append(batch['index'])
        return batch
    def encode(batch):
        encoded.append(batch['index'])
        return {'value': batch['index']}
    loader = mod.FrozenInputPrefetcher(
        [marker, {'index': 1}, marker, marker, {'index': 2}],
        device='cuda:0', prepare_fn=prepare, encode_fn=encode,
        asynchronous=asynchronous, defer_until_backward=deferred,
    )
    try:
        results = []
        for batch in loader:
            loader.synchronize()  # save/preview may quiesce a pending marker
            results.append(batch)
        assert prepared == encoded == [1, 2]
        assert len(results) == 5
        for i in [0, 2, 3]:
            assert results[i] == marker
            assert mod.PREFETCHED_INPUTS_KEY not in results[i]
        assert results[1][mod.PREFETCHED_INPUTS_KEY] == {'value': 1}
        assert results[4][mod.PREFETCHED_INPUTS_KEY] == {'value': 2}
        assert loader.num_prefetched == 2
    finally:
        loader.close()


@pytest.mark.skipif(__import__('os').environ.get('WALLX_TEST_CUDA') != '1', reason='explicit idle GPU test')
def test_real_cuda_async_preserves_values_rng_and_autocast():
    def run(asynchronous, deferred=False):
        torch.manual_seed(172)
        torch.cuda.manual_seed_all(172)
        batches=[{'x':torch.arange(64,dtype=torch.float32).view(8,8)+i} for i in range(4)]
        def prepare(batch):return dict(batch,mask=torch.rand(8,8,device='cuda'))
        def encode(batch):
            assert not torch.is_grad_enabled()
            return {'x':batch['x']@batch['x']+batch['mask']}
        loader=mod.FrozenInputPrefetcher(batches,device='cuda:0',encode_fn=encode,prepare_fn=prepare,asynchronous=asynchronous,defer_until_backward=deferred,context_fn=lambda:torch.autocast('cuda',dtype=torch.bfloat16))
        values=[]
        try:
            for batch in loader:
                values.append((batch[mod.PREFETCHED_INPUTS_KEY]['x'].cpu(),torch.rand(3,device='cuda').cpu()))
                loader.start_encoding()
        finally:loader.close()
        return values,torch.cuda.get_rng_state()
    eager,erng=run(False)
    for deferred in (False,True):
        asynchronous,arng=run(True,deferred)
        assert torch.equal(erng,arng)
        for e,a in zip(eager,asynchronous):
            for x,y in zip(e,a):torch.testing.assert_close(x,y,rtol=0,atol=0)
