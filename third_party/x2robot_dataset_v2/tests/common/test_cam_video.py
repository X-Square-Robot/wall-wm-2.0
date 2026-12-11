"""Camera mp4 resolution: one rule for "present" (a regular file with bytes)."""
from types import SimpleNamespace

from x2robot_dataset_v2.common.cam_video import resolve_cam_mp4, usable_mp4
from x2robot_dataset_v2.filters.reject_filter import RejectFilter


def _episode(path, video_root=None, cams=("face_view",)):
    return SimpleNamespace(path=str(path), video_root=video_root,
                           cam_mapping={c: c for c in cams})


def test_usable_mp4(tmp_path):
    full = tmp_path / "a.mp4"
    full.write_bytes(b"x")
    empty = tmp_path / "b.mp4"
    empty.write_bytes(b"")
    assert usable_mp4(str(full))
    assert not usable_mp4(str(empty))
    assert not usable_mp4(str(tmp_path / "missing.mp4"))
    assert not usable_mp4(str(tmp_path))          # a directory


def test_resolve_falls_back_to_video_root_for_an_empty_local_file(tmp_path):
    ep_dir = tmp_path / "topic" / "ep0"
    ep_dir.mkdir(parents=True)
    (ep_dir / "face_view.mp4").write_bytes(b"")
    root = tmp_path / "videos"
    (root / "ep0").mkdir(parents=True)
    (root / "ep0" / "face_view.mp4").write_bytes(b"x")
    ep = _episode(ep_dir, video_root=str(root))
    assert resolve_cam_mp4(ep, "face_view") == str(root / "ep0" / "face_view.mp4")
    assert not RejectFilter._missing_required_cams(None, ep)


def test_empty_local_file_without_video_root_is_missing(tmp_path):
    ep_dir = tmp_path / "ep0"
    ep_dir.mkdir()
    (ep_dir / "face_view.mp4").write_bytes(b"")
    ep = _episode(ep_dir)
    # resolution keeps the local path so the existence check can name it
    assert resolve_cam_mp4(ep, "face_view") == str(ep_dir / "face_view.mp4")
    assert RejectFilter._missing_required_cams(None, ep)


def test_present_local_file_passes(tmp_path):
    ep_dir = tmp_path / "ep0"
    ep_dir.mkdir()
    (ep_dir / "face_view.mp4").write_bytes(b"x")
    assert not RejectFilter._missing_required_cams(None, _episode(ep_dir))
