"""Manifest unit tests: flat path storage, path dedup."""
import numpy as np
import pytest

from x2robot_dataset_v2.streaming.manifest import Manifest


def mk(**kw):
    return Manifest([
        ("pick", 0.7, ["/store/pick/ep0", "/store/pick/ep1"]),
        ("fold", 0.3, ["/store/fold/ep0"]),
    ], **kw) if not kw else None


class TestManifest:
    def test_roundtrip(self):
        m = mk()
        assert len(m) == 3
        assert m.path(0) == "/store/pick/ep0"
        assert m.path(2) == "/store/fold/ep0"
        assert m.task_of.tolist() == [0, 0, 1]
        assert m.task_name(1) == "fold"
        assert np.allclose(m.ratios, [0.7, 0.3])

    def test_unicode_paths(self):
        m = Manifest([("t", 1.0, ["/store/任务/样本_0", "/store/任务/样本_1"])])
        assert m.path(1) == "/store/任务/样本_1"

    def test_validation(self):
        with pytest.raises(ValueError, match="sum to 1.0"):
            Manifest([("a", 0.5, ["/p"])])
        with pytest.raises(ValueError, match="no episodes"):
            Manifest([("a", 1.0, [])])
        with pytest.raises(ValueError, match="duplicate"):
            Manifest([("a", 0.5, ["/p"]), ("a", 0.5, ["/q"])])

    def test_memory_compact(self):
        """The incremental memory of 100K paths should be ~15 MB
        (blob+offsets), not the hundreds of MB of a Python list.  Rough
        check: size of the core structures."""
        paths = [f"/store/robot/10000/episode_{i:07d}" for i in range(100_000)]
        m = Manifest([("t", 1.0, paths)])
        core = len(m._blob) + m._offsets.nbytes + m.task_of.nbytes
        assert core < 15_000_000


class TestPathDedup:  # paths globally unique
    def test_duplicate_across_tasks_rejected(self):
        with pytest.raises(ValueError, match="duplicate episode path"):
            Manifest([("a", 0.5, ["/x/ep0", "/x/ep1"]),
                      ("b", 0.5, ["/x/ep1"])])

    def test_duplicate_within_task_rejected(self):
        with pytest.raises(ValueError, match="duplicate episode path"):
            Manifest([("a", 1.0, ["/x/ep0", "/x/ep0"])])
