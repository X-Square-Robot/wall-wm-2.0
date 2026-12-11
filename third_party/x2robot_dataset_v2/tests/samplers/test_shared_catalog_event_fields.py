"""Catalog roundtrip must preserve event-level slicing identity.

Without these columns, catalog-backed event training silently falls back
to the plain-instruction caption path (observed as EpisodeView missing
``event_caption_source`` on the first catalog-consuming full run).
"""

from dataclasses import replace

from x2robot_dataset_v2.samplers.shared_episode_catalog import (
    SharedEpisodeCatalog,
    make_episode_catalog_key,
)
from x2robot_dataset_v2.samplers.frame_index import X2RobotFrameIndex
from third_party.x2robot_dataset_v2.tests.conftest import make_episode


def _event_episode(path, bounds, source):
    ep = make_episode(path, num_frames=6, st_frame=0, ed_frame=6, length=6)
    return replace(
        ep,
        no_static_frames=list(range(bounds[0], bounds[1])),
        event_bounds=list(bounds),
        event_caption_source=source,
        end_effector_type="gripper-X",
    )


def test_event_fields_roundtrip(tmp_path):
    eps = [
        _event_episode("/t/ep0", (0, 4), "distribute"),
        _event_episode("/t/ep0", (4, 6), "subtask_generation"),
        make_episode("/t/ep1", num_frames=6, st_frame=0, ed_frame=6, length=6),
    ]
    index = X2RobotFrameIndex(eps)
    manifest = index.share_episode_catalog(
        namespace="test-ns", source_name="src", root_dir=str(tmp_path)
    )
    cat = SharedEpisodeCatalog(manifest["root"])

    v0, v1, v2 = (cat.resolve_episode(i) for i in range(3))
    assert v0.event_caption_source == "distribute"
    assert v0.event_bounds == [0, 4]
    assert v0.end_effector_type == "gripper-X"
    assert v1.event_caption_source == "subtask_generation"
    assert v1.event_bounds == [4, 6]
    assert v2.event_caption_source is None
    assert v2.event_bounds is None
    assert v0.scene_change_frames is None  # build-time only, not persisted

    d = v0.to_dict()
    assert d["event_caption_source"] == "distribute"
    assert d["event_bounds"] == [0, 4]


def test_key_changes_with_event_fields():
    base = make_episode("/t/ep0", num_frames=6, st_frame=0, ed_frame=6, length=6)
    with_event = replace(
        base, event_bounds=[0, 3], event_caption_source="distribute"
    )
    k1 = make_episode_catalog_key([base], namespace="n", source_name="s")
    k2 = make_episode_catalog_key([with_event], namespace="n", source_name="s")
    assert k1 != k2  # old catalogs auto-invalidate


def test_hq_caption_tristate_roundtrip(tmp_path):
    """The tier stamp must survive the catalog round-trip: caption_sources
    fields (e.g. ``human_segment_caption_list``) are not legacy HQ key names,
    so VGTextProcessor cannot re-infer the tier from event_caption_source."""
    eps = [
        replace(_event_episode("/t/ep0", (0, 4), "human_segment_caption_list"),
                hq_caption=True),
        replace(_event_episode("/t/ep0", (4, 6), "distribute"),
                hq_caption=False),
        _event_episode("/t/ep1", (0, 4), "distribute"),  # unset -> None
    ]
    index = X2RobotFrameIndex(eps)
    manifest = index.share_episode_catalog(
        namespace="test-ns", source_name="src", root_dir=str(tmp_path)
    )
    cat = SharedEpisodeCatalog(manifest["root"])

    v0, v1, v2 = (cat.resolve_episode(i) for i in range(3))
    assert v0.hq_caption is True
    assert v1.hq_caption is False
    assert v2.hq_caption is None
    assert v0.to_dict()["hq_caption"] is True


def test_key_changes_with_hq_caption():
    ep = _event_episode("/t/ep0", (0, 4), "human_segment_caption_list")
    keys = {
        make_episode_catalog_key(
            [replace(ep, hq_caption=hq)], namespace="n", source_name="s"
        )
        for hq in (None, False, True)
    }
    assert len(keys) == 3  # each tier state gets its own catalog
