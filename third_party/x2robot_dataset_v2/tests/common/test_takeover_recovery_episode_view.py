"""The recovery prefix must work on the shared catalog's EpisodeView (not a dataclass)."""
import random

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.common.takeover_recovery import TakeoverRecoveryWindow, _with_fields


def _episode(**kw):
    base = dict(path="/e", num_frames=200, st_frame=100, ed_frame=300, length=300,
                episode_type="domain_e", is_takeover_data=True, context_st_frame=0)
    base.update(kw)
    return Episode(**base)


class _View:
    """Mimics EpisodeView: attributes + to_dict(), no dataclass fields."""
    __slots__ = ("_ep",)

    def __init__(self, ep):
        self._ep = ep

    def __getattr__(self, name):
        return getattr(self._ep, name)

    def to_dict(self):
        d = {k: getattr(self._ep, k) for k in Episode.__dataclass_fields__}
        d["extra_catalog_only_key"] = 1  # must be dropped
        return d


def test_with_fields_dataclass_and_view():
    ep = _episode()
    for obj in (ep, _View(ep)):
        out = _with_fields(obj, st_frame=50, num_frames=250, iter_st=0, iter_ed=None)
        assert isinstance(out, Episode)
        assert (out.st_frame, out.num_frames, out.ed_frame, out.is_takeover_data) == (50, 250, 300, True)


def test_prepare_on_view_sets_prefix():
    prefix = TakeoverRecoveryWindow({"chunk_size": 16, "prefix_chunks": [1, 2], "probability": 1.0}, action_horizon=64)
    data = {"_episode": _View(_episode()), "_rng": random.Random(0), "_is_train": True, "_frame_local_idx": 7}
    out = prefix.prepare(data)
    assert out["takeover_prefix_steps"] in (16, 32)
    assert isinstance(out["_episode"], Episode)
    assert out["_episode"].st_frame == 100 - out["takeover_prefix_steps"] - 1
    assert out["_takeover_target_bounds"] == (100, 300)
