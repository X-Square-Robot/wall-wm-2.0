import contextlib
import json
import os
import threading

import pytest
import torch

from wall_x.trainer.fsdp_trainer.step_timing import StepTiming


class Log:
    def __init__(self):
        self.rows = []

    def info(self, line):
        self.rows.append(json.loads(line.split(" ", 1)[1]))


def test_disabled_is_transparent(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", lambda **kw: pytest.fail("disabled CUDA call"))
    timer = StepTiming(every=0, device="cuda")
    values = [object(), object()]
    assert list(timer.iterate(values, lambda: pytest.fail("disabled progress call"))) == values
    timer.mark("forward")
    timer.finish()
    assert not timer.pending


def test_resume_sampling_accumulation_and_local_identity(capsys):
    log = Log()
    timer = StepTiming(every=10, first=1, rank=8, local_rank=0, world_size=96, logger=log)
    for step, micro in [(30001, 0), (30001, 1), (30002, 0), (30010, 0)]:
        timer.begin(step, micro)
        timer.mark("forward")
        timer.finish()
    assert [(r["step"], r["micro_step"]) for r in log.rows] == [(30001, 0), (30001, 1), (30010, 0)]
    assert all(r["rank"] == 8 and r["world_size"] == 96 for r in log.rows)
    assert all(r["total_wall_s"] >= sum(r["wall_s"].values()) for r in log.rows)
    assert capsys.readouterr().out.count("[StepTiming]") == 3


def test_cuda_events_are_polled_without_synchronizing(monkeypatch):
    ready = False

    class Event:
        def __init__(self, **kw):
            pass

        def record(self, stream):
            pass

        def query(self):
            return ready

        def elapsed_time(self, end):
            assert ready
            return 12.5

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: object())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: pytest.fail("timing synchronized CUDA"))
    log = Log()
    timer = StepTiming(every=1, device="cuda", logger=log)
    timer.begin(30001)
    timer.mark("forward")
    timer.finish()
    assert len(timer.pending) == 1 and not log.rows
    ready = True
    timer.poll()
    assert log.rows[0]["cuda_stream_ms"]["forward"] == 12.5
    assert not timer.pending


def test_background_span_keeps_original_step_and_waits_for_completion():
    log = Log()
    timer = StepTiming(every=1, logger=log)
    timer.begin(10)
    frame = timer.capture()
    entered, release = threading.Event(), threading.Event()

    def work():
        with timer.span("prefetch_frozen_build", frame):
            entered.set()
            assert release.wait(5)

    thread = threading.Thread(target=work)
    thread.start()
    try:
        assert entered.wait(5)
        timer.finish()
        timer.begin(11)
        assert not log.rows
        release.set()
        thread.join(5)
        timer.finish()
        assert [r["step"] for r in log.rows] == [10, 11]
        assert "prefetch_frozen_build" in log.rows[0]["wall_s"]
        assert "prefetch_frozen_build" not in log.rows[1]["wall_s"]
    finally:
        release.set()
        thread.join(5)


def test_iterator_records_next_wait_and_does_not_change_values():
    log = Log()
    timer = StepTiming(every=1, logger=log)
    step = 5
    actual = []
    for value in timer.iterate([10, 20], lambda: (step, 0)):
        actual.append(value)
        timer.mark("forward")
        timer.finish()
        step += 1
    assert actual == [10, 20]
    assert [r["outcome"] for r in log.rows] == ["trained", "trained", "exhausted"]
    assert all("next_batch" in r["wall_s"] for r in log.rows)


@pytest.mark.skipif(os.environ.get("WALLX_TEST_CUDA") != "1", reason="explicit idle GPU test")
@pytest.mark.parametrize("asynchronous,deferred", [(False, False), (True, False), (True, True)])
def test_real_cuda_prefetch_timing_preserves_training_and_rng(asynchronous, deferred):
    from wall_x.trainer.fsdp_trainer.frozen_input_prefetch import FrozenInputPrefetcher, PREFETCHED_INPUTS_KEY

    def run(enabled):
        torch.manual_seed(93)
        torch.cuda.manual_seed_all(93)
        log = Log()
        timer = StepTiming(every=int(enabled), device="cuda:0", logger=log)
        weight = torch.nn.Parameter(torch.randn(8, 8, device="cuda"))
        optim = torch.optim.SGD([weight], lr=0.01)
        batches = [{"x": torch.arange(64, dtype=torch.float32).view(8, 8) + i} for i in range(4)]
        loader = FrozenInputPrefetcher(
            batches, device="cuda:0", asynchronous=asynchronous,
            defer_until_backward=deferred, timing=timer,
            prepare_fn=lambda b: dict(b, mask=torch.rand(8, 8, device="cuda")),
            encode_fn=lambda b: {"x": b["x"] @ b["x"] + b["mask"]},
            context_fn=contextlib.nullcontext,
        )
        step, losses = 30001, []
        try:
            for batch in timer.iterate(loader, lambda: (step, 0)):
                timer.mark("forward")
                loss = (batch[PREFETCHED_INPUTS_KEY]["x"] @ weight).square().mean() / 1e9
                loader.start_encoding()
                timer.mark("backward")
                loss.backward()
                timer.mark("optimizer")
                optim.step()
                optim.zero_grad()
                losses.append(loss.detach().cpu())
                timer.finish()
                step += 1
        finally:
            loader.close()
        torch.cuda.synchronize()  # Test teardown only; recorder never synchronizes.
        timer.poll()
        return weight.detach().cpu(), torch.stack(losses), torch.cuda.get_rng_state(), log.rows

    plain, sampled = run(False), run(True)
    for a, b in zip(plain[:3], sampled[:3]):
        assert torch.equal(a, b)
    trained = [r for r in sampled[3] if r["outcome"] == "trained"]
    assert len(trained) == 4
    assert all(r["cuda_ready"] for r in trained)
    assert any("prefetch_frozen_build" in r["cuda_stream_ms"] for r in trained)
