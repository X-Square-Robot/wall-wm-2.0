"""EventClipFilter ``instruction_fallback``: an LQ episode whose caption file
has no usable event source falls back to one whole-episode sub-episode
captioned with its plain ``instruction`` (v1 parity) unless the switch is off."""

import json

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.filters.event_clip_filter import EventClipFilter


def _episode(tmp_path, entry):
    ep = tmp_path / "topic" / "ep0"
    ep.mkdir(parents=True)
    with open(ep.parent / "instruction.json", "w") as f:
        json.dump({"ep0": entry}, f)
    return Episode(
        path=str(ep), num_frames=100, st_frame=0, ed_frame=100, length=100,
        episode_type="domain_x", no_static_frames=list(range(100)),
    )


def test_fallback_is_on_by_default(tmp_path):
    episode = _episode(tmp_path, {"instruction": "fold the towel neatly"})
    subs = EventClipFilter(min_clip_length=5, skip_interval=2).slice(episode)
    assert [s.event_caption_source for s in subs] == ["instruction"]
    assert list(subs[0].event_bounds) == [0, 100]


def test_fallback_off_yields_nothing(tmp_path):
    episode = _episode(tmp_path, {"instruction": "fold the towel neatly"})
    f = EventClipFilter(min_clip_length=5, skip_interval=2, instruction_fallback=False)
    assert f.slice(episode) == []


def test_fallback_off_keeps_real_events(tmp_path):
    episode = _episode(
        tmp_path,
        {"instruction": "fold the towel", "distribute": {"0 50": "pick up the towel"}},
    )
    f = EventClipFilter(min_clip_length=5, skip_interval=2, instruction_fallback=False)
    assert [tuple(s.event_bounds) for s in f.slice(episode)] == [(0, 50)]
