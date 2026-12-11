"""Tests for the Filter system: BaseFilter, FilterChain, and all concrete filters."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from typing import List, Optional
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.filters import (
    FILTER_PRIORITY,
    AngleOutlierFilter,
    BaseFilter,
    EventClipFilter,
    FilterChain,
    FilterResult,
    RejectFilter,
    ReportFilter,  # backward-compat alias of RejectFilter
    StaticFrameFilter,
    TakeoverFilter,
)
from x2robot_dataset_v2.filters.window_margin_filter import WindowMarginFilter
from x2robot_dataset_v2.samplers.frame_index import (
    _apply_filter_chain,
    _resolve_filter_workers,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------



def _placeholder_mp4(path: str) -> None:
    """A stand-in camera file: present means a regular file with bytes."""
    with open(path, "wb") as f:
        f.write(b"\0")

def _ep(
    path: str = "/data/topic/ep0",
    st: int = 0,
    ed: int = 100,
    no_static_frames: Optional[List[int]] = None,
    is_takeover_data: bool = False,
    instruction: Optional[str] = None,
    cam_mapping: Optional[dict] = None,
    source_type: str = "action",
    episode_type: str = "domain_x",
) -> Episode:
    # Default cam_mapping is empty so RejectFilter's require_cams check
    # (default ON) is a no-op for episodes that don't explicitly declare
    # cameras. Tests that exercise the cam check pass cam_mapping=...
    return Episode(
        path=path,
        num_frames=ed - st,
        st_frame=st,
        ed_frame=ed,
        length=ed,
        episode_type=episode_type,
        task_name="others",
        source_type=source_type,
        cam_mapping=cam_mapping if cam_mapping is not None else {},
        no_static_frames=no_static_frames,
        is_takeover_data=is_takeover_data,
        instruction=instruction,
    )


def _write_indexed_jsonl_topic(root, samples):
    os.makedirs(root, exist_ok=True)
    jsonl_path = os.path.join(root, "data.jsonl")
    offsets = []
    pos = 0
    with open(jsonl_path, "wb") as f:
        for sample in samples:
            offsets.append(pos)
            raw = (json.dumps(sample, ensure_ascii=False) + "\n").encode("utf-8")
            f.write(raw)
            pos += len(raw)
    np.asarray(offsets, dtype="<u8").tofile(os.path.join(root, "data.index"))
    with open(os.path.join(root, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"num_samples": len(samples)}, f)
    return jsonl_path


def _mm_jsonl_ep(jsonl_path, n):
    return Episode(
        path=jsonl_path,
        num_frames=n,
        st_frame=0,
        ed_frame=n,
        length=n,
        episode_type="multimodal_pixmo",
        task_name="mm",
        source_type="multimodal",
        st_index=0,
        ed_index=n,
    )


# ---------------------------------------------------------------------------
# FilterChain tests
# ---------------------------------------------------------------------------


class TestFilterChain:
    """Test FilterChain priority sorting and short-circuit behavior."""

    def test_priority_auto_sorting(self):
        """Filters are always sorted by FILTER_PRIORITY regardless of input order."""
        chain = FilterChain([
            AngleOutlierFilter(),
            EventClipFilter(),
            TakeoverFilter(),
            StaticFrameFilter(),
            RejectFilter(),
            WindowMarginFilter(),
        ])
        types = [f.filter_type for f in chain.filters]
        assert types == [
            "reject",
            "static_frame",
            "takeover",
            "event_clip",
            "angle_outlier",
            "window_margin",
        ]

    def test_priority_sorting_reverse_order(self):
        """Even fully reversed order gets sorted correctly."""
        chain = FilterChain([
            EventClipFilter(),
            AngleOutlierFilter(),
            TakeoverFilter(),
            StaticFrameFilter(),
            RejectFilter(),
        ])
        priorities = [FILTER_PRIORITY[f.filter_type] for f in chain.filters]
        assert priorities == sorted(priorities)

    def test_builtin_filters_declare_sorted_unique_output(self):
        chain = FilterChain([
            AngleOutlierFilter(),
            EventClipFilter(),
            TakeoverFilter(),
            StaticFrameFilter(),
            RejectFilter(),
            WindowMarginFilter(),
        ])

        assert all(f.guarantees_sorted_unique_output for f in chain.filters)
        assert chain.guarantees_sorted_unique_output is True

    def test_custom_filter_defaults_to_unknown_output_contract(self):
        class CustomFilter(BaseFilter):
            filter_type = "report"

            def apply(self, episode, frame_indices=None):
                return list(range(episode.st_frame, episode.ed_frame))

        filt = CustomFilter()
        chain = FilterChain([filt])

        assert filt.guarantees_sorted_unique_output is False
        assert chain.guarantees_sorted_unique_output is False

    def test_empty_result_short_circuits(self):
        """FilterChain returns early when any filter produces an empty result."""

        class AlwaysRejectFilter(BaseFilter):
            filter_type = "report"

            def apply(self, episode, frame_indices=None):
                return []

        class ShouldNotReachFilter(BaseFilter):
            filter_type = "static_frame"

            def apply(self, episode, frame_indices=None):
                raise AssertionError("This filter should not be reached")

        chain = FilterChain([ShouldNotReachFilter(), AlwaysRejectFilter()])
        ep = _ep()
        result = chain.apply(ep)
        assert result == []

    def test_passthrough_when_all_accept(self):
        """All filters pass through -- result should be the frame indices."""

        class PassthroughFilter(BaseFilter):
            filter_type = "report"

            def apply(self, episode, frame_indices=None):
                if frame_indices is None:
                    return list(range(episode.st_frame, episode.ed_frame))
                return frame_indices

        chain = FilterChain([PassthroughFilter()])
        ep = _ep(st=0, ed=10)
        result = chain.apply(ep)
        assert result == list(range(10))

    def test_empty_chain(self):
        """Empty FilterChain preserves all candidate frames."""
        chain = FilterChain([])
        ep = _ep(st=0, ed=10)
        result = chain.apply(ep)
        assert result == list(range(10))

    def test_source_scope_skips_filter_without_rejecting_episode(self):
        """Out-of-scope filters pass the episode through unchanged."""

        class ActionOnlyRejectFilter(BaseFilter):
            filter_type = "report"
            DEFAULT_INCLUDE_SOURCE_TYPES = ("action",)

            def apply(self, episode, frame_indices=None):
                return []

        ep = _ep(
            st=0,
            ed=10,
            source_type="multimodal",
            episode_type="multimodal_pixmo",
        )
        chain = FilterChain([ActionOnlyRejectFilter()])

        assert chain.apply(ep) == list(range(10))

    def test_set_scope_include_source_types_overrides_default(self):
        """YAML-provided include_source_types can widen a filter's default scope."""

        class ActionOnlyRejectFilter(BaseFilter):
            filter_type = "report"
            DEFAULT_INCLUDE_SOURCE_TYPES = ("action",)

            def apply(self, episode, frame_indices=None):
                return []

        f = ActionOnlyRejectFilter()
        f.set_scope(include_source_types=["multimodal"])
        ep = _ep(
            st=0,
            ed=10,
            source_type="multimodal",
            episode_type="multimodal_pixmo",
        )

        assert FilterChain([f]).apply(ep) == []

    def test_default_source_scope_is_serialized_in_config(self):
        """Default source scopes affect filtering and are serialized."""
        cfg = StaticFrameFilter().to_config()
        assert cfg["scope_source_types"] == ["action"]

    def test_len(self):
        chain = FilterChain([RejectFilter(), StaticFrameFilter()])
        assert len(chain) == 2

    def test_repr(self):
        chain = FilterChain([RejectFilter(), StaticFrameFilter()])
        assert "RejectFilter" in repr(chain)
        assert "StaticFrameFilter" in repr(chain)


# ---------------------------------------------------------------------------
# RejectFilter tests (formerly ReportFilter — class was renamed)
# ---------------------------------------------------------------------------


class TestRejectFilter:
    """Behaviour tests for RejectFilter.

    All four built-in checks are covered:
      1. report.json blocklist
      2. dirty_episodes_files
      3. require_cams
      4. check_frame_alignment (ffprobe is mocked)
    """

    # -- Check 1: report.json blocklist ------------------------------------

    def test_no_report_file_passes_through(self):
        """When report.json doesn't exist, episode passes unchanged."""
        ep = _ep(path="/nonexistent/topic/ep0")
        f = RejectFilter()
        result = f.apply(ep)
        assert result == list(range(0, 100))

    def test_report_rejects_flagged_episode(self):
        """Episode name found in report.json under invalid key -> rejected."""
        with tempfile.TemporaryDirectory() as topic_dir:
            ep_name = "ep_bad"
            ep_path = os.path.join(topic_dir, ep_name)
            os.makedirs(ep_path, exist_ok=True)

            report = {"vague_sample": [ep_name], "out_of_3_sigma": []}
            with open(os.path.join(topic_dir, "report.json"), "w") as fp:
                json.dump(report, fp)

            ep = _ep(path=ep_path, st=0, ed=10)
            f = RejectFilter()
            result = f.apply(ep)
            assert result == []

    def test_report_passes_compliant_episode(self):
        """Episode name NOT in report.json -> passes through."""
        with tempfile.TemporaryDirectory() as topic_dir:
            ep_name = "ep_good"
            ep_path = os.path.join(topic_dir, ep_name)
            os.makedirs(ep_path, exist_ok=True)

            report = {"vague_sample": ["ep_other"]}
            with open(os.path.join(topic_dir, "report.json"), "w") as fp:
                json.dump(report, fp)

            ep = _ep(path=ep_path, st=0, ed=10)
            f = RejectFilter()
            result = f.apply(ep)
            assert result == list(range(10))

    def test_report_subset_hit(self):
        """Only the matching key matters; other keys are irrelevant."""
        with tempfile.TemporaryDirectory() as topic_dir:
            ep_name = "ep_partial"
            ep_path = os.path.join(topic_dir, ep_name)
            os.makedirs(ep_path, exist_ok=True)

            report = {
                "vague_sample": [],
                "out_of_3_sigma": [ep_name],
                "some_unknown_key": [ep_name],
            }
            with open(os.path.join(topic_dir, "report.json"), "w") as fp:
                json.dump(report, fp)

            ep = _ep(path=ep_path, st=0, ed=5)
            f = RejectFilter()
            result = f.apply(ep)
            # "out_of_3_sigma" is in DEFAULT_INVALID_KEYS -> rejected
            assert result == []

    def test_custom_invalid_keys(self):
        """Custom invalid_keys override the defaults."""
        with tempfile.TemporaryDirectory() as topic_dir:
            ep_name = "ep_custom"
            ep_path = os.path.join(topic_dir, ep_name)
            os.makedirs(ep_path, exist_ok=True)

            report = {"my_custom_key": [ep_name]}
            with open(os.path.join(topic_dir, "report.json"), "w") as fp:
                json.dump(report, fp)

            ep = _ep(path=ep_path, st=0, ed=5)

            # Default keys won't catch "my_custom_key"
            f_default = RejectFilter()
            assert f_default.apply(ep) == list(range(5))

            # Custom keys DO catch it
            f_custom = RejectFilter(invalid_keys={"my_custom_key"})
            assert f_custom.apply(ep) == []

    def test_preserves_incoming_indices(self):
        """When frame_indices is provided, RejectFilter returns it as-is (if passing)."""
        ep = _ep(path="/nonexistent/topic/ep0")
        f = RejectFilter()
        incoming = [5, 10, 15]
        result = f.apply(ep, incoming)
        assert result == [5, 10, 15]

    # -- Multimodal consistency ---------------------------------------------

    def test_multimodal_consistency_filters_bad_jsonl_samples(self, tmp_path):
        image_path = tmp_path / "ok.jpg"
        image_path.write_bytes(b"not decoded, only opened")
        samples = [
            {
                "image": "",
                "text": [{"role": "user", "text": "plain QA"}],
            },
            {
                "image": [str(image_path)],
                "text": [{"role": "user", "text": "<image> question"}],
            },
            {
                "image": [str(image_path)],
                "text": [{"role": "user", "text": "<image> twice <image>"}],
            },
            {
                "image": [str(tmp_path / "missing.jpg")],
                "text": [{"role": "user", "text": "<image> missing"}],
            },
        ]
        jsonl_path = _write_indexed_jsonl_topic(tmp_path / "topic", samples)
        report_path = tmp_path / "bad.jsonl"
        f = RejectFilter(
            multimodal={
                "consistency": {
                    "enabled": True,
                    "report_path": str(report_path),
                }
            }
        )

        result = f.apply(_mm_jsonl_ep(jsonl_path, len(samples)))

        assert result == [0, 1]
        records = [
            json.loads(line)
            for line in report_path.read_text(encoding="utf-8").splitlines()
        ]
        assert [r["sample_idx"] for r in records] == [2, 3]
        assert records[0]["reason"] == "image_token_count_mismatch"
        assert records[0]["image_ref_count"] == 1
        assert records[0]["image_token_count"] == 2
        assert records[1]["reason"] == "image_missing"

    def test_multimodal_consistency_ignores_numbered_image_tags(self, tmp_path):
        jsonl_path = _write_indexed_jsonl_topic(
            tmp_path / "topic",
            [{
                "image": "",
                "text": [{"role": "user", "text": "see <image2> only"}],
            }],
        )
        f = RejectFilter(multimodal={"consistency": {"enabled": True}})

        assert f.apply(_mm_jsonl_ep(jsonl_path, 1)) == [0]

    def test_multimodal_consistency_normalizes_conversations_schema(self, tmp_path):
        image_path = tmp_path / "ok.jpg"
        image_path.write_bytes(b"readable")
        samples = [
            {
                "image": [str(image_path)],
                "conversations": [
                    {"from": "human", "value": "<image> question"},
                    {"from": "gpt", "value": "answer"},
                ],
            },
            {
                "image": [str(image_path)],
                "conversations": [
                    {"from": "human", "value": "<image> twice <image>"},
                    {"from": "gpt", "value": "answer"},
                ],
            },
        ]
        jsonl_path = _write_indexed_jsonl_topic(tmp_path / "topic", samples)
        report_path = tmp_path / "bad.jsonl"
        f = RejectFilter(
            multimodal={
                "consistency": {
                    "enabled": True,
                    "report_path": str(report_path),
                }
            }
        )

        assert f.apply(_mm_jsonl_ep(jsonl_path, len(samples))) == [0]
        records = [
            json.loads(line)
            for line in report_path.read_text(encoding="utf-8").splitlines()
        ]
        assert records[0]["sample_idx"] == 1
        assert records[0]["reason"] == "image_token_count_mismatch"

    def test_multimodal_consistency_rejects_directory_image_ref(self, tmp_path):
        jsonl_path = _write_indexed_jsonl_topic(
            tmp_path / "topic",
            [{
                "image": [str(tmp_path)],
                "text": [{"role": "user", "text": "<image> directory"}],
            }],
        )
        report_path = tmp_path / "bad.jsonl"
        f = RejectFilter(
            multimodal={
                "consistency": {
                    "enabled": True,
                    "report_path": str(report_path),
                }
            }
        )

        assert f.apply(_mm_jsonl_ep(jsonl_path, 1)) == []
        record = json.loads(report_path.read_text(encoding="utf-8"))
        assert record["reason"] == "image_not_regular_file"

    def test_multimodal_consistency_rejects_invalid_image_ref_type(self, tmp_path):
        jsonl_path = _write_indexed_jsonl_topic(
            tmp_path / "topic",
            [{
                "image": [123],
                "text": [{"role": "user", "text": "<image> bad type"}],
            }],
        )
        f = RejectFilter(multimodal={"consistency": {"enabled": True}})

        assert f.apply(_mm_jsonl_ep(jsonl_path, 1)) == []

    def test_multimodal_consistency_report_limits_and_summary(self, tmp_path):
        samples = [
            {
                "image": [123],
                "text": [{"role": "user", "text": "<image> bad type"}],
            },
            {
                "image": [456],
                "text": [{"role": "user", "text": "<image> bad type"}],
            },
            {
                "image": [str(tmp_path / "missing.jpg")],
                "text": [{"role": "user", "text": "<image> missing"}],
            },
        ]
        jsonl_path = _write_indexed_jsonl_topic(tmp_path / "topic", samples)
        report_path = tmp_path / "bad.jsonl"
        summary_path = tmp_path / "summary.jsonl"
        f = RejectFilter(
            multimodal={
                "consistency": {
                    "enabled": True,
                    "report": {
                        "path": str(report_path),
                        "summary_path": str(summary_path),
                        "max_records_per_topic": 2,
                        "max_records_per_reason_per_topic": 1,
                    },
                }
            }
        )

        assert f.apply(_mm_jsonl_ep(jsonl_path, len(samples))) == []

        records = [
            json.loads(line)
            for line in report_path.read_text(encoding="utf-8").splitlines()
        ]
        assert len(records) == 2
        assert [r["reason"] for r in records] == [
            "invalid_image_ref_type",
            "image_missing",
        ]

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert summary["total_bad_samples"] == 3
        assert summary["stored_records"] == 2
        assert summary["dropped_records"] == 1
        assert summary["reason_counts"] == {
            "invalid_image_ref_type": 2,
            "image_missing": 1,
        }

    def test_multimodal_consistency_rejects_non_object_jsonl_item(self, tmp_path):
        jsonl_path = _write_indexed_jsonl_topic(
            tmp_path / "topic",
            [["not", "an", "object"]],
        )
        report_path = tmp_path / "bad.jsonl"
        f = RejectFilter(
            multimodal={
                "consistency": {
                    "enabled": True,
                    "report_path": str(report_path),
                }
            }
        )

        assert f.apply(_mm_jsonl_ep(jsonl_path, 1)) == []
        record = json.loads(report_path.read_text(encoding="utf-8"))
        assert record["reason"] == "invalid_jsonl_item_type"
        assert record["item_type"] == "list"

    def test_multimodal_consistency_rejects_permission_denied_image(
        self, tmp_path, monkeypatch
    ):
        image_path = tmp_path / "blocked.jpg"
        image_path.write_bytes(b"existing but inaccessible")
        jsonl_path = _write_indexed_jsonl_topic(
            tmp_path / "topic",
            [{
                "image": [str(image_path)],
                "text": [{"role": "user", "text": "<image> blocked"}],
            }],
        )
        report_path = tmp_path / "bad.jsonl"
        f = RejectFilter(
            multimodal={
                "consistency": {
                    "enabled": True,
                    "report_path": str(report_path),
                }
            }
        )

        monkeypatch.setattr(
            RejectFilter,
            "_probe_image_access",
            staticmethod(
                lambda path: {
                    "reason": "image_permission_denied",
                    "image_path": path,
                }
            ),
        )

        assert f.apply(_mm_jsonl_ep(jsonl_path, 1)) == []
        record = json.loads(report_path.read_text(encoding="utf-8"))
        assert record["reason"] == "image_permission_denied"

    def test_multimodal_consistency_disabled_by_default(self, tmp_path):
        jsonl_path = _write_indexed_jsonl_topic(
            tmp_path / "topic",
            [{
                "image": [str(tmp_path / "missing.jpg")],
                "text": [{"role": "user", "text": "<image> missing"}],
            }],
        )

        assert RejectFilter().apply(_mm_jsonl_ep(jsonl_path, 1)) == [0]

    def test_multimodal_consistency_to_config_excludes_report_path(self, tmp_path):
        f = RejectFilter(
            multimodal={
                "consistency": {
                    "enabled": True,
                    "check_image_access": True,
                    "report_path": str(tmp_path / "bad.jsonl"),
                    "report": {
                        "path": str(tmp_path / "bad_nested.jsonl"),
                        "summary_path": str(tmp_path / "summary.jsonl"),
                        "max_records_per_topic": 1,
                    },
                }
            }
        )

        cfg = f.to_config()
        consistency = cfg["params"]["multimodal"]["consistency"]
        assert consistency["enabled"] is True
        assert consistency["check_image_access"] is True
        assert "report_path" not in consistency
        assert "report" not in consistency

    # -- Check 2: dirty_episodes_files -------------------------------------

    def test_dirty_files_rejects_listed_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            topic_dir = os.path.join(tmp, "topic")
            ep_name = "ep_dirty"
            ep_path = os.path.join(topic_dir, ep_name)
            os.makedirs(ep_path, exist_ok=True)

            dirty_path = os.path.join(tmp, "dirty.json")
            with open(dirty_path, "w") as fp:
                json.dump({topic_dir: [ep_name]}, fp)

            ep = _ep(path=ep_path, st=0, ed=5)
            f = RejectFilter(dirty_episodes_files=[dirty_path])
            assert f.apply(ep) == []

    def test_dirty_files_no_match_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            topic_dir = os.path.join(tmp, "topic")
            ep_path = os.path.join(topic_dir, "ep_clean")
            os.makedirs(ep_path, exist_ok=True)

            dirty_path = os.path.join(tmp, "dirty.json")
            with open(dirty_path, "w") as fp:
                json.dump({topic_dir: ["other_ep"]}, fp)

            ep = _ep(path=ep_path, st=0, ed=5)
            f = RejectFilter(dirty_episodes_files=[dirty_path])
            assert f.apply(ep) == list(range(5))

    def test_dirty_files_missing_file_warns_but_no_error(self, caplog):
        # Should not raise, only warn.
        f = RejectFilter(dirty_episodes_files=["/no/such/file.json"])
        ep = _ep(path="/nonexistent/topic/ep0")
        result = f.apply(ep)
        assert result == list(range(100))

    def test_dirty_files_multi_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            topic_dir = os.path.join(tmp, "topic")
            ep_path = os.path.join(topic_dir, "ep_x")
            os.makedirs(ep_path, exist_ok=True)

            f1 = os.path.join(tmp, "d1.json")
            f2 = os.path.join(tmp, "d2.json")
            with open(f1, "w") as fp:
                json.dump({topic_dir: ["other"]}, fp)
            with open(f2, "w") as fp:
                # ep_x listed in second file → must still be caught
                json.dump({topic_dir: ["ep_x"]}, fp)

            ep = _ep(path=ep_path, st=0, ed=5)
            f = RejectFilter(dirty_episodes_files=[f1, f2])
            assert f.apply(ep) == []

    def test_dirty_files_string_value_accepted(self):
        """Per-topic value can be a string (single episode) or list."""
        with tempfile.TemporaryDirectory() as tmp:
            topic_dir = os.path.join(tmp, "topic")
            ep_path = os.path.join(topic_dir, "ep_solo")
            os.makedirs(ep_path, exist_ok=True)

            dirty_path = os.path.join(tmp, "dirty.json")
            with open(dirty_path, "w") as fp:
                json.dump({topic_dir: "ep_solo"}, fp)  # string, not list

            ep = _ep(path=ep_path, st=0, ed=5)
            f = RejectFilter(dirty_episodes_files=[dirty_path])
            assert f.apply(ep) == []

    # -- Check 3: require_cams ---------------------------------------------

    def test_require_cams_missing_rejects(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep_path = os.path.join(tmp, "topic", "ep0")
            os.makedirs(ep_path, exist_ok=True)
            # cam_mapping declares 2 cams but no mp4s exist on disk.
            ep = _ep(
                path=ep_path,
                st=0,
                ed=5,
                cam_mapping={"faceImg": "front", "leftImg": "left"},
            )
            # Disable alignment to isolate require_cams under test.
            f = RejectFilter(require_cams=True, check_frame_alignment=False)
            assert f.apply(ep) == []

    def test_require_cams_present_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep_path = os.path.join(tmp, "topic", "ep0")
            os.makedirs(ep_path, exist_ok=True)
            for cam in ("faceImg", "leftImg"):
                _placeholder_mp4(os.path.join(ep_path, f"{cam}.mp4"))

            ep = _ep(
                path=ep_path,
                st=0,
                ed=5,
                cam_mapping={"faceImg": "front", "leftImg": "left"},
            )
            # Metadata alignment is independent of decoded-frame alignment.
            f = RejectFilter(
                require_cams=True,
                check_frame_alignment=False,
                check_metadata_frame_alignment=False,
            )
            assert f.apply(ep) == list(range(5))

    def test_require_cams_empty_mapping_passes(self):
        """Empty cam_mapping = no requirement."""
        ep = _ep(path="/nonexistent/topic/ep0", cam_mapping={})
        f = RejectFilter(require_cams=True, check_frame_alignment=False)
        assert f.apply(ep) == list(range(100))

    def test_require_cams_disabled_skips_check(self):
        ep = _ep(
            path="/nonexistent/topic/ep0",
            cam_mapping={"faceImg": "front"},
        )
        f = RejectFilter(
            require_cams=False,
            check_frame_alignment=False,
            check_metadata_frame_alignment=False,
        )
        assert f.apply(ep) == list(range(100))

    # -- Check 4: frame alignment ------------------------------------------

    def test_frame_alignment_match_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep_path = os.path.join(tmp, "topic", "ep0")
            os.makedirs(ep_path, exist_ok=True)
            _placeholder_mp4(os.path.join(ep_path, "faceImg.mp4"))

            ep = _ep(
                path=ep_path,
                st=0,
                ed=100,
                cam_mapping={"faceImg": "front"},
            )
            with patch(
                "x2robot_dataset_v2.filters.reject_filter.probe_frame_count",
                return_value=100,
            ):
                f = RejectFilter(
                    check_frame_alignment=True,
                    check_metadata_frame_alignment=False,
                )
                assert f.apply(ep) == list(range(100))

    def test_frame_alignment_mismatch_rejects_and_writes_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep_path = os.path.join(tmp, "topic", "ep0")
            os.makedirs(ep_path, exist_ok=True)
            _placeholder_mp4(os.path.join(ep_path, "faceImg.mp4"))

            report_path = os.path.join(tmp, "reports", "fm.jsonl")
            ep = _ep(
                path=ep_path,
                st=0,
                ed=100,
                cam_mapping={"faceImg": "front"},
            )
            with patch(
                "x2robot_dataset_v2.filters.reject_filter.probe_frame_count",
                return_value=97,  # 3 frames short
            ):
                f = RejectFilter(
                    check_frame_alignment=True,
                    check_metadata_frame_alignment=False,
                    alignment_report_path=report_path,
                )
                assert f.apply(ep) == []

            assert os.path.isfile(report_path)
            with open(report_path) as fp:
                records = [json.loads(line) for line in fp]
            assert len(records) == 1
            assert records[0]["reason"] == "frame_mismatch"
            assert records[0]["expected"] == 100
            assert records[0]["cam_frames"] == {"faceImg": 97}
            assert records[0]["path"] == ep_path

    def test_frame_alignment_within_tolerance_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep_path = os.path.join(tmp, "topic", "ep0")
            os.makedirs(ep_path, exist_ok=True)
            _placeholder_mp4(os.path.join(ep_path, "faceImg.mp4"))

            ep = _ep(path=ep_path, st=0, ed=100,
                     cam_mapping={"faceImg": "front"})
            with patch(
                "x2robot_dataset_v2.filters.reject_filter.probe_frame_count",
                return_value=98,
            ):
                f = RejectFilter(
                    check_frame_alignment=True,
                    check_metadata_frame_alignment=False,
                    alignment_tolerance=2,
                )
                assert f.apply(ep) == list(range(100))

    def test_frame_alignment_probe_error_rejects(self):
        from x2robot_dataset_v2.filters.reject_filter import FFprobeError

        with tempfile.TemporaryDirectory() as tmp:
            ep_path = os.path.join(tmp, "topic", "ep0")
            os.makedirs(ep_path, exist_ok=True)
            _placeholder_mp4(os.path.join(ep_path, "faceImg.mp4"))

            report_path = os.path.join(tmp, "fm.jsonl")
            ep = _ep(path=ep_path, st=0, ed=100,
                     cam_mapping={"faceImg": "front"})
            with patch(
                "x2robot_dataset_v2.filters.reject_filter.probe_frame_count",
                side_effect=FFprobeError("moov atom not found"),
            ):
                f = RejectFilter(
                    check_frame_alignment=True,
                    check_metadata_frame_alignment=False,
                    alignment_report_path=report_path,
                )
                assert f.apply(ep) == []

            with open(report_path) as fp:
                records = [json.loads(line) for line in fp]
            assert records[0]["reason"] == "probe_error"
            assert "moov atom" in records[0]["error"]

    def test_frame_alignment_no_report_path_still_rejects(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep_path = os.path.join(tmp, "topic", "ep0")
            os.makedirs(ep_path, exist_ok=True)
            _placeholder_mp4(os.path.join(ep_path, "faceImg.mp4"))

            ep = _ep(path=ep_path, st=0, ed=100,
                     cam_mapping={"faceImg": "front"})
            with patch(
                "x2robot_dataset_v2.filters.reject_filter.probe_frame_count",
                return_value=50,
            ):
                f = RejectFilter(
                    check_frame_alignment=True,
                    check_metadata_frame_alignment=False,
                )
                assert f.apply(ep) == []
            # No report path configured → no file written
            assert not any(
                fn.endswith(".jsonl") for fn in os.listdir(tmp)
            )

    def test_metadata_frame_alignment_runs_when_precise_alignment_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep_path = os.path.join(tmp, "topic", "ep0")
            os.makedirs(ep_path, exist_ok=True)
            _placeholder_mp4(os.path.join(ep_path, "faceImg.mp4"))

            report_path = os.path.join(tmp, "fm.jsonl")
            ep = _ep(
                path=ep_path,
                st=0,
                ed=100,
                cam_mapping={"faceImg": "front"},
            )
            with patch(
                "x2robot_dataset_v2.filters.reject_filter.probe_metadata_frame_count",
                return_value=97,
            ), patch(
                "x2robot_dataset_v2.filters.reject_filter.probe_frame_count"
            ) as precise_probe:
                f = RejectFilter(
                    check_frame_alignment=False,
                    alignment_report_path=report_path,
                )
                assert f.apply(ep) == []
                precise_probe.assert_not_called()

            with open(report_path) as fp:
                records = [json.loads(line) for line in fp]
            assert records[0]["reason"] == "frame_metadata_mismatch"
            assert records[0]["expected"] == 100
            assert records[0]["cam_frames"] == {"faceImg": 97}

    def test_metadata_frame_alignment_unavailable_fails_open(self):
        from x2robot_dataset_v2.filters.reject_filter import FFprobeError

        with tempfile.TemporaryDirectory() as tmp:
            ep_path = os.path.join(tmp, "topic", "ep0")
            os.makedirs(ep_path, exist_ok=True)
            _placeholder_mp4(os.path.join(ep_path, "faceImg.mp4"))

            ep = _ep(
                path=ep_path,
                st=0,
                ed=100,
                cam_mapping={"faceImg": "front"},
            )
            with patch(
                "x2robot_dataset_v2.filters.reject_filter.probe_metadata_frame_count",
                side_effect=FFprobeError("nb_frames missing"),
            ), patch(
                "x2robot_dataset_v2.filters.reject_filter.probe_frame_count"
            ) as precise_probe:
                f = RejectFilter(check_frame_alignment=False)
                assert f.apply(ep) == list(range(100))
                precise_probe.assert_not_called()

    def test_metadata_frame_alignment_missing_executable_fails_closed(self):
        from x2robot_dataset_v2.filters.reject_filter import FFprobeNotFoundError

        with tempfile.TemporaryDirectory() as tmp:
            ep_path = os.path.join(tmp, "topic", "ep0")
            os.makedirs(ep_path, exist_ok=True)
            _placeholder_mp4(os.path.join(ep_path, "faceImg.mp4"))
            ep = _ep(path=ep_path, st=0, ed=100, cam_mapping={"faceImg": "front"})
            with patch(
                "x2robot_dataset_v2.filters.reject_filter.probe_metadata_frame_count",
                side_effect=FFprobeNotFoundError("configured executable missing"),
            ):
                f = RejectFilter(check_frame_alignment=False)
                with pytest.raises(FFprobeNotFoundError):
                    f.apply(ep)

    # -- to_config stability -----------------------------------------------

    def test_to_config_includes_dirty_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirty_path = os.path.join(tmp, "dirty.json")
            with open(dirty_path, "w") as fp:
                json.dump({"/topic": ["ep0"]}, fp)

            f = RejectFilter(dirty_episodes_files=[dirty_path])
            cfg = f.to_config()
            assert cfg["type"] == "reject"
            assert "dirty_files" in cfg["params"]
            entry = cfg["params"]["dirty_files"][0]
            assert entry["path"] == dirty_path
            assert "sha256" in entry
            assert "lines" in entry
            # Raw paths and report path absent from serialized config.
            assert "dirty_episodes_files" not in cfg["params"]
            assert "alignment_report_path" not in cfg["params"]

    def test_to_config_omits_alignment_report_path(self):
        f = RejectFilter(
            check_frame_alignment=True,
            alignment_report_path="/tmp/report.jsonl",
        )
        cfg = f.to_config()
        # alignment_report_path is a side-effect target and should not be
        # serialized.
        assert "alignment_report_path" not in cfg.get("params", {})
        # The precise decoded-frame check toggle remains visible in to_config.
        assert cfg["params"]["check_frame_alignment"] is True

    def test_to_config_changes_when_precise_alignment_enabled(self):
        """Enabling decoded-frame alignment changes serialized config."""
        a = RejectFilter().to_config()
        b = RejectFilter(check_frame_alignment=True).to_config()
        assert a != b
        assert a["params"]["check_frame_alignment"] is False
        assert a["params"]["check_metadata_frame_alignment"] is True
        assert b["params"]["check_frame_alignment"] is True

    def test_static_frame_to_config_fingerprints_normalizer_stats_file(self, tmp_path):
        stats_path = tmp_path / "normalizer_keys.json"
        stats_bytes = b'{"domain_x": {}}\n'
        stats_path.write_bytes(stats_bytes)

        f = StaticFrameFilter(
            normalizer_config={
                "stats_file": str(stats_path),
                "min_key": "q001",
                "delta_key": "delta_001",
            },
            action_keys={"height": 1},
        )

        cfg = f.to_config()
        stats_entry = cfg["params"]["normalizer_config"]["stats_file"]
        assert stats_entry == {
            "sha256": hashlib.sha256(stats_bytes).hexdigest(),
            "size": len(stats_bytes),
        }
        assert str(stats_path) not in json.dumps(cfg, sort_keys=True)

        stats_path.write_bytes(b'{"domain_x": {"height": {}}}\n')
        changed = StaticFrameFilter(
            normalizer_config={
                "stats_file": str(stats_path),
                "min_key": "q001",
                "delta_key": "delta_001",
            },
            action_keys={"height": 1},
        ).to_config()
        assert changed != cfg

    def test_static_frame_to_config_includes_mapping_and_velocity_derivation(self):
        cfg = StaticFrameFilter(
            action_keys={"velocity_decomposed": 3},
            action_key_mapping={"velocity_decomposed": "velocity_decomposed_odom"},
            compute_velocity_decomposed={
                "enabled": True,
                "source_keys": ["velocity_decomposed_odom", "velocity_decomposed"],
                "compute_from": "car_pose",
                "target_key": "velocity_decomposed",
            },
        ).to_config()

        params = cfg["params"]
        assert params["action_key_mapping"] == {
            "velocity_decomposed": "velocity_decomposed_odom"
        }
        assert params["compute_velocity_decomposed"] == {
            "enabled": True,
            "source_keys": ["velocity_decomposed_odom", "velocity_decomposed"],
            "compute_from": "car_pose",
            "target_key": "velocity_decomposed",
            "compute_config": None,
        }

    def test_short_circuit_order_is_report_then_dirty_then_cams(self):
        """When report.json hits, dirty/cam/align checks must not run."""
        with tempfile.TemporaryDirectory() as tmp:
            topic_dir = os.path.join(tmp, "topic")
            ep_name = "ep_bad"
            ep_path = os.path.join(topic_dir, ep_name)
            os.makedirs(ep_path, exist_ok=True)

            with open(os.path.join(topic_dir, "report.json"), "w") as fp:
                json.dump({"vague_sample": [ep_name]}, fp)

            # No mp4s on disk; cam_mapping declares one. Probe must NOT be called.
            ep = _ep(path=ep_path, st=0, ed=5,
                     cam_mapping={"faceImg": "front"})
            with patch(
                "x2robot_dataset_v2.filters.reject_filter.probe_frame_count",
            ) as mock_probe:
                f = RejectFilter(
                    require_cams=True,
                    check_frame_alignment=True,
                )
                assert f.apply(ep) == []
                mock_probe.assert_not_called()


# ---------------------------------------------------------------------------
# ReportFilter deprecation tests (backward compatibility + rename guidance)
# ---------------------------------------------------------------------------


class TestReportFilterDeprecation:
    """``ReportFilter`` and YAML ``type: report`` still work, but emit a
    one-shot ``FutureWarning`` per process to guide migration."""

    def setup_method(self):
        # Each test starts with a clean dedup set so warnings actually fire.
        from x2robot_dataset_v2.filters import reject_filter
        reject_filter._LEGACY_NAMES_WARNED.clear()

    # -- Subclass relationship --------------------------------------------

    def test_report_filter_is_subclass(self):
        assert issubclass(ReportFilter, RejectFilter)

    def test_legacy_import_path_works(self):
        # The shim module must keep delivering the name, even though the
        # class object itself now lives in reject_filter.
        from x2robot_dataset_v2.filters.report_filter import (
            ReportFilter as LegacyReportFilter,
        )
        # Subclass identity from the shim matches the package-level alias.
        assert LegacyReportFilter is ReportFilter

    def test_isinstance_works_through_alias(self):
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("ignore", FutureWarning)
            f = ReportFilter()
        assert isinstance(f, RejectFilter)
        assert f.filter_type == "reject"

    # -- Warning behaviour -------------------------------------------------

    def test_python_legacy_emits_future_warning(self):
        with pytest.warns(FutureWarning, match="ReportFilter.*deprecated"):
            ReportFilter()

    def test_python_legacy_warns_only_once_per_process(self):
        import warnings as _w
        with pytest.warns(FutureWarning):
            ReportFilter()
        # Second construction must NOT warn again.
        with _w.catch_warnings():
            _w.simplefilter("error", FutureWarning)
            ReportFilter()  # would raise if a FutureWarning was emitted

    def test_new_name_does_not_warn(self):
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("error", FutureWarning)
            RejectFilter()  # never warns

    def test_suppress_via_env_var(self, monkeypatch):
        from x2robot_dataset_v2.filters import reject_filter
        reject_filter._LEGACY_NAMES_WARNED.clear()
        monkeypatch.setenv("X2_SUPPRESS_RENAME_WARNINGS", "1")
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("error", FutureWarning)
            ReportFilter()  # silent under env var

    def test_yaml_type_report_emits_warning(self):
        # Reproduce the dispatch path from X2RobotDataset.from_config.
        from x2robot_dataset_v2.filters import (
            AngleOutlierFilter,
            EventClipFilter,
            RejectFilter as _Reject,
            StaticFrameFilter,
            TakeoverFilter,
            WindowMarginFilter,
        )

        def _legacy_report_factory(*args, **kwargs):
            kwargs.setdefault("_legacy_name", "type:report")
            return _Reject(*args, **kwargs)

        _FILTER_MAP = {
            "reject": _Reject,
            "report": _legacy_report_factory,
        }
        with pytest.warns(FutureWarning, match="type:report.*deprecated"):
            _FILTER_MAP["report"]()

    def test_yaml_type_reject_no_warning(self):
        from x2robot_dataset_v2.filters import RejectFilter as _Reject
        _FILTER_MAP = {"reject": _Reject}
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("error", FutureWarning)
            _FILTER_MAP["reject"]()  # silent


# ---------------------------------------------------------------------------
# StaticFrameFilter tests
# ---------------------------------------------------------------------------


class TestStaticFrameFilter:

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="mode must be"):
            StaticFrameFilter(mode="invalid")

    def test_precomputed_no_static_frames(self):
        """When episode.no_static_frames is set, use it directly."""
        ep = _ep(st=0, ed=10, no_static_frames=[0, 2, 5, 8, 9])
        f = StaticFrameFilter()
        result = f.apply(ep)
        # frame_indices = [0..9], filtered by precomputed set {0,2,5,8,9}
        assert result == [0, 2, 5, 8, 9]

    def test_precomputed_respects_incoming_indices(self):
        """Precomputed path intersects with incoming frame_indices."""
        ep = _ep(st=0, ed=10, no_static_frames=[0, 2, 5, 8, 9])
        f = StaticFrameFilter()
        result = f.apply(ep, [0, 1, 2, 3])
        assert result == [0, 2]

    def test_strict_mode_online(self):
        """Online strict mode: diff vs last selected frame."""
        # Create a simple action array: frames 0-9, monotonically increasing
        action_array = np.zeros((10, 3), dtype=np.float32)
        for i in range(10):
            action_array[i] = [i * 0.1, i * 0.2, i * 0.3]

        f = StaticFrameFilter(mode="strict", threshold=0.004, keep_tail_ratio=0.1)
        ep = _ep(st=0, ed=10, no_static_frames=None)

        with patch.object(f, "_load_action_array", return_value=action_array):
            result = f.apply(ep)
        # All frames should differ from each other enough (after normalization)
        assert len(result) > 0
        assert result[0] == 0  # first frame always kept

    def test_ratio_mode_online(self):
        """Online ratio mode: mean absolute value threshold."""
        action_array = np.zeros((10, 3), dtype=np.float32)
        # Make some frames have very low action values
        action_array[0] = [0, 0, 0]
        for i in range(1, 10):
            action_array[i] = [i * 0.5, i * 0.3, i * 0.4]

        f = StaticFrameFilter(mode="ratio", threshold=0.004, keep_tail_ratio=0.1)
        ep = _ep(st=0, ed=10)

        with patch.object(f, "_load_action_array", return_value=action_array):
            result = f.apply(ep)
        assert len(result) > 0
        assert result[0] == 0  # first frame always kept

    def test_tail_frames_always_kept(self):
        """Frames in the tail portion are unconditionally kept.

        v1 uses strictly-greater: ``frame_idx > num_frames * remove_static_ratio``.
        With keep_tail_ratio=0.5 and 20 frames, tail_boundary = 20 * 0.5 = 10.0,
        so frames > 10 (i.e. 11-19) are kept.  Frame 10 itself is NOT in tail.
        """
        # All frames have identical action -> all static
        action_array = np.ones((20, 3), dtype=np.float32)

        f = StaticFrameFilter(mode="strict", threshold=0.1, keep_tail_ratio=0.5)
        ep = _ep(st=0, ed=20)

        with patch.object(f, "_load_action_array", return_value=action_array):
            result = f.apply(ep)
        # first frame always kept + tail frames (> 10, i.e. 11-19) = 10 frames
        assert 0 in result
        for i in range(11, 20):
            assert i in result
        # Frame 10 is at boundary, NOT in tail (v1 uses strictly-greater)
        assert 10 not in result

    def test_no_action_data_passes_through(self):
        """If action data can't be loaded, all frames pass through."""
        f = StaticFrameFilter()
        ep = _ep(st=0, ed=10)
        with patch.object(f, "_load_action_array", return_value=None):
            result = f.apply(ep)
        assert result == list(range(10))

    def test_no_normalizer_config_uses_legacy_path(self):
        """Without normalizer_config, _compute_legacy is called (not _compute_with_normalizer)."""
        action_array = np.zeros((10, 3), dtype=np.float32)
        for i in range(10):
            action_array[i] = [i * 0.1, i * 0.2, i * 0.3]

        f = StaticFrameFilter(mode="strict", threshold=0.004)
        # Confirm no normalizer is set
        assert f._normalizer is None

        ep = _ep(st=0, ed=10, no_static_frames=None)

        with patch.object(
            f, "_compute_legacy", wraps=f._compute_legacy
        ) as mock_legacy:
            with patch.object(f, "_load_action_array", return_value=action_array):
                result = f.apply(ep)
            mock_legacy.assert_called_once()

        assert len(result) > 0
        assert result[0] == 0  # first frame always kept

    def test_action_keys_feed_normalizer_key_dims(self):
        f = StaticFrameFilter(
            normalizer_config={"type": "none"},
            action_keys={"follow_left_pos": 3, "follow_gripper": 1},
        )

        assert f.action_keys == ["follow_left_pos", "follow_gripper"]
        assert f._key_dims == {"follow_left_pos": 3, "follow_gripper": 1}
        assert f._normalizer is not None

    def test_relative_mask_uses_configured_model_dims(self):
        action_data = {
            "follow_left_rot": np.zeros((6, 3), dtype=np.float32),
            "velocity_decomposed": np.zeros((6, 3), dtype=np.float32),
        }

        action_keys = {
            "follow_left_rot": 6,
            "velocity_decomposed": 3,
            "missing_height": 1,
        }
        mask = StaticFrameFilter(
            normalize_mode="keyed_minmax", action_keys=action_keys
        )._build_relative_mask(
            ["follow_left_rot", "velocity_decomposed", "missing_height"],
            action_data,
            key_dims=action_keys,
        )

        assert mask.tolist() == [False] * 6 + [True] * 3 + [False]

    def test_normalizer_path_rotation_6d_relative_mask_dim_match(self):
        action_data = {
            "follow_left_rot": np.zeros((6, 3), dtype=np.float32),
            "velocity_decomposed": np.ones((6, 3), dtype=np.float32) * 0.01,
            "missing_height": np.zeros((6,), dtype=np.float32),
        }
        f = StaticFrameFilter(
            normalizer_config={"type": "none"},
            action_keys={
                "follow_left_rot": 6,
                "velocity_decomposed": 3,
                "missing_height": 1,
            },
            rotation_keys=["follow_left_rot"],
            rotation_repr="rotation_6d",
            rotation_source_repr="euler",
        )
        ep = _ep(st=0, ed=5, no_static_frames=None)

        with patch.object(f, "_load_keyed_action_data", return_value=action_data):
            result = f.apply(ep)

        assert len(f._is_relative_mask) == 10
        assert result[0] == 0

    def test_normalizer_config_requires_explicit_action_keys(self):
        with pytest.raises(ValueError, match="requires explicit action_keys"):
            StaticFrameFilter(normalizer_config={"type": "none"})

    def test_empty_input(self):
        f = StaticFrameFilter()
        ep = _ep(st=0, ed=10)
        result = f.apply(ep, [])
        assert result == []

    def test_load_keyed_action_data_list_picks_first_present(self):
        """List mapping: picks first candidate present in the raw JSON."""
        model_key = "ee_pos"
        first_key = "follow_left_position"
        second_key = "robot_left_pose_related_position_offset"

        f = StaticFrameFilter(
            action_keys=[model_key],
            action_key_mapping={model_key: [first_key, second_key]},
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep_name = "ep0"
            ep_path = os.path.join(tmpdir, ep_name)
            os.makedirs(ep_path)
            with open(os.path.join(ep_path, f"{ep_name}.json"), "w") as fh:
                json.dump(
                    {
                        first_key: [[1.0, 1.0]] * 5,
                        second_key: [[9.0, 9.0]] * 5,
                    },
                    fh,
                )
            ep = _ep(path=ep_path, st=0, ed=5)
            result = f._load_keyed_action_data(ep)

        assert result is not None
        assert np.allclose(result[model_key], 1.0)

    def test_load_keyed_action_data_list_falls_through(self):
        """List mapping: when first candidate is absent, falls back to second."""
        model_key = "ee_pos"
        first_key = "follow_left_position"
        second_key = "robot_left_pose_related_position_offset"

        f = StaticFrameFilter(
            action_keys=[model_key],
            action_key_mapping={model_key: [first_key, second_key]},
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep_name = "ep0"
            ep_path = os.path.join(tmpdir, ep_name)
            os.makedirs(ep_path)
            with open(os.path.join(ep_path, f"{ep_name}.json"), "w") as fh:
                json.dump({second_key: [[2.0, 2.0]] * 5}, fh)
            ep = _ep(path=ep_path, st=0, ed=5)
            result = f._load_keyed_action_data(ep)

        assert result is not None
        assert np.allclose(result[model_key], 2.0)

    def test_load_keyed_action_data_computes_velocity_decomposed(self):
        """StaticFrameFilter derives velocity_decomposed before key mapping."""
        f = StaticFrameFilter(
            action_keys={"velocity_decomposed": 3},
            compute_velocity_decomposed=True,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ep_name = "ep0"
            ep_path = os.path.join(tmpdir, ep_name)
            os.makedirs(ep_path)
            car_pose = [[i * 0.001, 0.0, 0.0] for i in range(20)]
            with open(os.path.join(ep_path, f"{ep_name}.json"), "w") as fh:
                json.dump({"car_pose": car_pose}, fh)
            ep = _ep(path=ep_path, st=0, ed=20)
            result = f._load_keyed_action_data(ep)

        assert result is not None
        assert "velocity_decomposed" in result
        assert result["velocity_decomposed"].shape == (20, 3)
        assert np.isfinite(result["velocity_decomposed"]).all()


class TestStaticFrameFilterSliceAndKeyedMinMax:
    """Regression: action_key_mapping slice DSL (``key[:-1]``) must resolve, and
    when ``action_keys`` is set WITHOUT a normalizer, per-episode min-max must run
    over ONLY those keys (not every numeric JSON key).

    Guards against a silent no-op with joint-relative configs, where
    ``master_right_arm_joints_relative -> master_right_joint_pos[:-1]``
    failed to resolve (literal dict lookup) and the legacy path read all keys
    (incl. noisy wrench/force) so nothing looked static.
    """

    def _write_episode(self, tmp_path):
        ep_name = "ep0"
        ep_dir = tmp_path / ep_name
        ep_dir.mkdir()
        # 20 frames: master_right_joint_pos is 7-dim, static for value-index 0..9
        # then moving. A noisy wrench key changes every frame and MUST be ignored.
        data = []
        for i in range(20):
            jp = [1.0] * 7 if i < 10 else [1.0 + (i - 9) * 0.2] * 7
            data.append({
                "master_right_joint_pos": jp,
                "master_right_gripper": 0.0,
                "right_wrench_ext_world_force": [float(i % 3) * 5.0] * 3,
            })
        (ep_dir / f"{ep_name}.json").write_text(json.dumps({"total": 20, "data": data}))
        return str(ep_dir)

    def _episode(self, ep_dir):
        return Episode(
            path=ep_dir, num_frames=20, st_frame=0, ed_frame=20, length=20,
            episode_type="domain_e", task_name="others", cam_mapping={},
            action_key_mapping={
                "master_right_arm_joints_relative": "master_right_joint_pos[:-1]",
                "master_right_gripper": "master_right_gripper",
            },
        )

    def test_slice_mapping_resolves_and_filters(self, tmp_path):
        ep = self._episode(self._write_episode(tmp_path))
        f = StaticFrameFilter(
            mode="strict", threshold=0.01, keep_tail_ratio=0.0,
            action_keys={"master_right_arm_joints_relative": 6, "master_right_gripper": 1},
        )  # no normalizer_config -> keyed per-episode min-max path
        result = f.apply(ep)
        assert len(result) < 20          # not a no-op
        assert result[0] == 0            # first frame always kept
        assert 5 not in result           # clearly static -> dropped
        assert any(i in result for i in (13, 15, 17))  # moving frames kept

    def test_keyed_minmax_ignores_nonaction_keys(self, tmp_path):
        """Only action_keys drive the decision; the per-frame wrench noise must
        not keep otherwise-static frames."""
        ep = self._episode(self._write_episode(tmp_path))
        f = StaticFrameFilter(
            mode="strict", threshold=0.01, keep_tail_ratio=0.0,
            action_keys={"master_right_arm_joints_relative": 6, "master_right_gripper": 1},
        )
        result = f.apply(ep)
        assert 5 not in result and 7 not in result

    def test_normalize_mode_default_inference_matches_legacy_dispatch(self):
        """normalize_mode is an optional explicit declaration; when unset, the
        inferred mode reproduces the historical dispatch exactly (no behavior
        change): normalizer -> global_stats, action_keys-only -> keyed_minmax,
        neither -> all_keys_minmax. Explicit values override + validate."""
        # default inference (unchanged behavior)
        assert StaticFrameFilter(
            action_keys={"k": 6},
        ).normalize_mode == "keyed_minmax"
        assert StaticFrameFilter().normalize_mode == "all_keys_minmax"
        # explicit override
        assert StaticFrameFilter(
            normalize_mode="all_keys_minmax", action_keys={"k": 6},
        ).normalize_mode == "all_keys_minmax"
        # validation
        with pytest.raises(ValueError, match="requires explicit action_keys"):
            StaticFrameFilter(normalize_mode="keyed_minmax")
        with pytest.raises(ValueError, match="must be one of"):
            StaticFrameFilter(normalize_mode="bogus", action_keys=["k"])


# ---------------------------------------------------------------------------
# TakeoverFilter tests
# ---------------------------------------------------------------------------


class TestTakeoverFilter:

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="mode must be"):
            TakeoverFilter(mode="invalid")

    def test_exclude_mode_with_takeover_episode(self):
        """Exclude mode on a takeover episode -> empty list."""
        ep = _ep(is_takeover_data=True)
        f = TakeoverFilter(mode="exclude")
        result = f.apply(ep)
        assert result == []

    def test_only_mode_with_takeover_episode(self):
        """Only mode on a takeover episode -> all frames kept."""
        ep = _ep(is_takeover_data=True, st=0, ed=10)
        f = TakeoverFilter(mode="only")
        result = f.apply(ep)
        assert result == list(range(10))

    def test_exclude_mode_no_takeover_no_json(self):
        """Exclude mode, non-takeover episode, no JSON -> pass through."""
        ep = _ep(path="/nonexistent/topic/ep0", is_takeover_data=False, st=0, ed=10)
        f = TakeoverFilter(mode="exclude")
        result = f.apply(ep)
        assert result == list(range(10))

    def test_only_mode_no_takeover_no_json(self):
        """Only mode, non-takeover, no takeover ranges -> empty."""
        ep = _ep(path="/nonexistent/topic/ep0", is_takeover_data=False, st=0, ed=10)
        f = TakeoverFilter(mode="only")
        result = f.apply(ep)
        assert result == []

    def test_exclude_with_ranges(self):
        """Exclude mode removes frames within takeover ranges."""
        f = TakeoverFilter(mode="exclude")
        ep = _ep(is_takeover_data=False, st=0, ed=20)

        with patch.object(f, "_load_takeover_ranges", return_value=[(5, 10)]):
            result = f.apply(ep)
        # Frames 5-9 excluded, 0-4 and 10-19 remain
        expected = list(range(0, 5)) + list(range(10, 20))
        assert result == expected

    def test_only_with_ranges(self):
        """Only mode keeps only frames within takeover ranges."""
        f = TakeoverFilter(mode="only")
        ep = _ep(is_takeover_data=False, st=0, ed=20)

        with patch.object(f, "_load_takeover_ranges", return_value=[(5, 10), (15, 18)]):
            result = f.apply(ep)
        expected = list(range(5, 10)) + list(range(15, 18))
        assert result == expected

    def test_empty_input(self):
        f = TakeoverFilter(mode="exclude")
        ep = _ep(st=0, ed=10)
        result = f.apply(ep, [])
        assert result == []


# ---------------------------------------------------------------------------
# AngleOutlierFilter tests
# ---------------------------------------------------------------------------


class TestAngleOutlierFilter:

    def test_no_angle_data_passes_through(self):
        """No rotation data -> all frames pass."""
        f = AngleOutlierFilter()
        ep = _ep(st=0, ed=20)
        with patch.object(f, "_load_angle_data", return_value={}):
            result = f.apply(ep)
        assert result == list(range(20))

    def test_normal_values_no_filtering(self):
        """Smooth angle data -> no outliers detected."""
        f = AngleOutlierFilter(sigma_threshold=3.0, window_extend=2)
        ep = _ep(st=0, ed=50)

        # Smooth linear data: no spikes
        smooth_data = np.linspace(0, 1, 50).reshape(50, 1).astype(np.float32)
        angle_data = {"follow_right_ee_rotation": smooth_data}

        with patch.object(f, "_load_angle_data", return_value=angle_data):
            result = f.apply(ep)
        assert result == list(range(50))

    def test_outlier_spike_detected(self):
        """A spike in angle data should be detected and removed with window."""
        f = AngleOutlierFilter(sigma_threshold=3.0, window_extend=2)
        ep = _ep(st=0, ed=50)

        # Smooth data with a spike at frame 25
        smooth_data = np.zeros((50, 1), dtype=np.float32)
        for i in range(50):
            smooth_data[i, 0] = float(i) * 0.01
        # Insert a large spike at frame 25
        smooth_data[25, 0] = 100.0

        angle_data = {"follow_right_ee_rotation": smooth_data}

        with patch.object(f, "_load_angle_data", return_value=angle_data):
            result = f.apply(ep)

        # Frame 25 and its window should be removed
        # The diff spike is at diff[24] (24->25) and diff[25] (25->26)
        # So outlier frames: {24, 25, 26}
        # With window_extend=2: {22,23,24,25,26,27,28} should be removed
        for frame in [24, 25, 26]:
            assert frame not in result
        # Frames far from the spike should be preserved
        assert 0 in result
        assert 49 in result

    def test_window_extend(self):
        """Window extend should remove frames around the outlier."""
        f = AngleOutlierFilter(sigma_threshold=2.0, window_extend=5)
        ep = _ep(st=0, ed=100)

        # Create data with a single spike at frame 50
        data = np.zeros((100, 1), dtype=np.float32)
        data[50, 0] = 1000.0  # huge spike

        angle_data = {"follow_right_ee_rotation": data}

        with patch.object(f, "_load_angle_data", return_value=angle_data):
            result = f.apply(ep)

        # Frames around 49-51 +/- 5 should be excluded
        result_set = set(result)
        # At minimum, frame 50 should be excluded
        assert 50 not in result_set
        # Frames far from spike should remain
        assert 0 in result_set
        assert 99 in result_set

    def test_preserves_incoming_indices(self):
        """Filter only returns subset of incoming frame_indices."""
        f = AngleOutlierFilter(sigma_threshold=3.0, window_extend=0)
        ep = _ep(st=0, ed=50)

        data = np.zeros((50, 1), dtype=np.float32)
        data[25, 0] = 1000.0

        angle_data = {"follow_right_ee_rotation": data}
        incoming = [0, 10, 20, 25, 30, 40]

        with patch.object(f, "_load_angle_data", return_value=angle_data):
            result = f.apply(ep, incoming)

        # All results should be subset of incoming
        assert all(i in incoming for i in result)


# ---------------------------------------------------------------------------
# EventClipFilter tests
# ---------------------------------------------------------------------------


class TestEventClipFilter:

    def test_multiple_events_return_frame_indices(self):
        """Multiple annotated events return combined frame indices."""
        f = EventClipFilter(min_length=5)
        ep = _ep(st=0, ed=200, instruction="fallback")

        instruction_info = {
            "distribute": {
                "0 100": "pick up cup",
                "100 200": "place cup",
            }
        }

        with patch.object(f, "_load_instruction_info", return_value=instruction_info):
            result = f.apply(ep)

        assert all(isinstance(i, int) for i in result)
        # Should cover frames from both events
        assert 0 in result
        assert 99 in result
        assert 100 in result
        assert 199 in result
        assert len(result) == 200

    def test_min_length_constraint(self):
        """Events shorter than min_length produce no frames."""
        f = EventClipFilter(min_length=50)
        ep = _ep(st=0, ed=200)

        # Event is only 10 frames long -- below min_length
        instruction_info = {"distribute": {"0 10": "too short"}}

        with patch.object(f, "_load_instruction_info", return_value=instruction_info):
            result = f.apply(ep)

        assert result == []

    def test_no_instruction_returns_empty(self):
        """No instruction info at all -> empty result."""
        f = EventClipFilter()
        ep = _ep()

        with patch.object(f, "_load_instruction_info", return_value=None):
            result = f.apply(ep)
        assert result == []

    def test_fallback_to_episode_instruction(self):
        """When no structured events but instruction exists -> all frames kept."""
        f = EventClipFilter(min_length=5)
        ep = _ep(st=0, ed=50, instruction="do something")

        instruction_info = {"instruction": "do something"}

        with patch.object(f, "_load_instruction_info", return_value=instruction_info):
            result = f.apply(ep)

        assert result == list(range(0, 50))

    def test_valid_set_filters_frames(self):
        """When frame_indices is provided, result is intersected with it."""
        f = EventClipFilter(min_length=5)
        ep = _ep(st=0, ed=100)

        instruction_info = {"distribute": {"0 20": "short event"}}
        # Only frames 0-4 are valid (5 frames), which is exactly min_length
        valid_indices = list(range(0, 5))

        with patch.object(f, "_load_instruction_info", return_value=instruction_info):
            result = f.apply(ep, valid_indices)

        # Only valid frames within the event range should be returned
        assert result == [0, 1, 2, 3, 4]

    def test_valid_set_below_min_length_rejects(self):
        """Event with too few valid frames is rejected."""
        f = EventClipFilter(min_length=10)
        ep = _ep(st=0, ed=100)

        instruction_info = {"distribute": {"0 20": "event"}}
        valid_indices = list(range(0, 5))  # only 5 valid, need 10

        with patch.object(f, "_load_instruction_info", return_value=instruction_info):
            result = f.apply(ep, valid_indices)

        assert result == []

    def test_distribute_takes_priority_over_subtask(self):
        """v1 parity: distribute events win; subtask_generation is ignored
        whenever distribute is non-empty."""
        f = EventClipFilter(min_length=5)
        ep = _ep(st=0, ed=200)

        instruction_info = {
            "distribute": {"0 50": "event a"},
            "subtask_generation": {"50 100": "event b"},
        }

        with patch.object(f, "_load_instruction_info", return_value=instruction_info):
            result = f.apply(ep)

        assert result == list(range(0, 50))

    def test_subtask_used_when_distribute_empty(self):
        """v1 parity: subtask_generation events are used only as fallback."""
        f = EventClipFilter(min_length=5)
        ep = _ep(st=0, ed=200)

        instruction_info = {
            "distribute": {},
            "subtask_generation": {"50 100": "event b"},
        }

        with patch.object(f, "_load_instruction_info", return_value=instruction_info):
            result = f.apply(ep)

        assert result == list(range(50, 100))

    def test_no_subtask_generation_disables_fallback(self):
        """no_subtask_generation=True ignores subtask events entirely;
        falls through to the plain-instruction pass-through."""
        f = EventClipFilter(min_length=5, no_subtask_generation=True)
        ep = _ep(st=0, ed=200, instruction="fold the clothes")

        instruction_info = {
            "instruction": "fold the clothes",
            "subtask_generation": {"50 100": "event b"},
        }

        with patch.object(f, "_load_instruction_info", return_value=instruction_info):
            result = f.apply(ep)

        assert result == list(range(0, 200))


class TestStructuredInstructionPathStrict:
    """Structured instruction_path: v1-parity strict caption sourcing.

    v1's vg_processor reads captions only from the instruction_path template
    files; episodes absent from them are silently skipped.  The structured
    ``{"hq": [...], "lq": [...]}`` form has no Strategy 1-3 fallback
    (topic-local instruction.json, episode JSON, episode.instruction) by
    construction, so both sides select the same events.  (It absorbed the
    former ``template_captions_only`` knob: flat ``[t0, t1..tn]`` + strict ==
    ``{"hq": [t0], "lq": [t1..tn]}``.)
    """

    def _episode_dir(self, tmp_path, topic_instruction: Optional[dict] = None):
        topic = tmp_path / "robot1" / "topicA"
        ep_dir = topic / "ep0"
        ep_dir.mkdir(parents=True)
        if topic_instruction is not None:
            (topic / "instruction.json").write_text(json.dumps(topic_instruction))
        return ep_dir

    def _template(self, tmp_path, content: dict) -> str:
        cap_dir = tmp_path / "captions" / "robot1" / "topicA"
        cap_dir.mkdir(parents=True)
        (cap_dir / "instruction.json").write_text(json.dumps(content))
        return str(tmp_path / "captions" / "{robot_id}" / "{topic_id}"
                   / "instruction.json")

    def test_topic_local_fallback_disabled(self, tmp_path):
        """Strategy-1 fallback (topic instruction.json) yields no events."""
        ep_dir = self._episode_dir(
            tmp_path,
            topic_instruction={"ep0": {"distribute": {"0 40": "local cap"}}},
        )
        ep = _ep(path=str(ep_dir), st=0, ed=40)

        default = EventClipFilter(min_length=5)
        strict = EventClipFilter(
            min_length=5,
            instruction_path={"hq": [], "lq": [str(tmp_path / "missing.json")]},
        )
        assert default.apply(ep) == list(range(0, 40))
        assert strict.apply(ep) == []

    def test_episode_instruction_fallback_disabled(self, tmp_path):
        """Strategy-3 fallback (episode.instruction) yields no events."""
        ep_dir = self._episode_dir(tmp_path)
        ep = _ep(path=str(ep_dir), st=0, ed=40, instruction="do something")

        default = EventClipFilter(min_length=5)
        strict = EventClipFilter(
            min_length=5,
            instruction_path={"hq": [], "lq": [str(tmp_path / "missing.json")]},
        )
        assert default.apply(ep) == list(range(0, 40))
        assert strict.apply(ep) == []

    def test_template_hit_identical_to_flat(self, tmp_path):
        """Template-sourced events match between flat and structured forms."""
        ep_dir = self._episode_dir(
            tmp_path,
            topic_instruction={"ep0": {"distribute": {"0 40": "local cap"}}},
        )
        template = self._template(
            tmp_path, {"ep0": {"distribute": {"0 20": "template cap"}}}
        )
        ep = _ep(path=str(ep_dir), st=0, ed=40)

        flat = EventClipFilter(min_length=5, instruction_path=[template])
        structured = EventClipFilter(
            min_length=5, instruction_path={"hq": [], "lq": [template]},
        )
        assert flat.apply(ep) == structured.apply(ep) == list(range(0, 20))


# ---------------------------------------------------------------------------
# WindowMarginFilter tests
# ---------------------------------------------------------------------------


class TestWindowMarginFilter:

    def test_trims_left_and_right(self):
        """Basic trim: removes left_margin from start, right_margin from end."""
        f = WindowMarginFilter(left_margin=2, right_margin=3)
        ep = _ep(st=0, ed=20)
        indices = list(range(20))
        result = f.apply(ep, indices)
        assert result == list(range(2, 17))

    def test_no_margins_passthrough(self):
        """With zero margins the filter is a no-op."""
        f = WindowMarginFilter(left_margin=0, right_margin=0)
        ep = _ep(st=0, ed=10)
        indices = list(range(10))
        result = f.apply(ep, indices)
        assert result == list(range(10))

    def test_frame_indices_none_uses_episode_range(self):
        """When frame_indices is None, defaults to full episode range."""
        f = WindowMarginFilter(left_margin=1, right_margin=1)
        ep = _ep(st=5, ed=15)
        result = f.apply(ep)
        # Default: [5..14], trim 1 from each side -> [6..13]
        assert result == list(range(6, 14))

    def test_episode_too_short_returns_empty(self):
        """Episode shorter than left+right margins returns empty list."""
        f = WindowMarginFilter(left_margin=5, right_margin=5)
        ep = _ep(st=0, ed=20)
        indices = list(range(8))  # 8 frames; need 10 -> empty
        result = f.apply(ep, indices)
        assert result == []

    def test_exactly_margin_length_returns_empty(self):
        """When left_margin + right_margin == len(frame_indices), result is empty."""
        f = WindowMarginFilter(left_margin=3, right_margin=3)
        ep = _ep(st=0, ed=10)
        result = f.apply(ep, list(range(6)))
        assert result == []

    def test_empty_input_returns_empty(self):
        """Empty input frame list returns empty list."""
        f = WindowMarginFilter(left_margin=2, right_margin=2)
        ep = _ep(st=0, ed=10)
        result = f.apply(ep, [])
        assert result == []

    def test_only_left_margin(self):
        """Only left_margin set; right side untouched."""
        f = WindowMarginFilter(left_margin=3, right_margin=0)
        ep = _ep(st=0, ed=10)
        result = f.apply(ep, list(range(10)))
        assert result == list(range(3, 10))

    def test_only_right_margin(self):
        """Only right_margin set; left side untouched."""
        f = WindowMarginFilter(left_margin=0, right_margin=4)
        ep = _ep(st=0, ed=10)
        result = f.apply(ep, list(range(10)))
        assert result == list(range(0, 6))

    def test_non_contiguous_indices(self):
        """Works correctly on non-contiguous index lists (e.g. after static removal)."""
        f = WindowMarginFilter(left_margin=2, right_margin=2)
        ep = _ep(st=0, ed=100)
        indices = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]  # 10 entries
        result = f.apply(ep, indices)
        # Trim 2 from each end: [10, 15, 20, 25, 30, 35]
        assert result == [10, 15, 20, 25, 30, 35]

    def test_filter_type(self):
        """filter_type is 'window_margin'."""
        assert WindowMarginFilter.filter_type == "window_margin"

    def test_priority_is_last(self):
        """window_margin priority is higher than all other built-in filters."""
        wm_priority = FILTER_PRIORITY["window_margin"]
        other_priorities = [
            FILTER_PRIORITY[t]
            for t in ["report", "static_frame", "takeover", "event_clip", "angle_outlier"]
        ]
        assert all(wm_priority > p for p in other_priorities)

    def test_in_filter_chain_runs_last(self):
        """WindowMarginFilter placed first in list ends up last after sorting."""
        chain = FilterChain([
            WindowMarginFilter(left_margin=1, right_margin=1),
            RejectFilter(),
        ])
        types = [f.filter_type for f in chain.filters]
        assert types[-1] == "window_margin"


# ---------------------------------------------------------------------------
# _apply_filter_chain integration tests
# ---------------------------------------------------------------------------


class TestApplyFilterChain:
    """Test the _apply_filter_chain helper that integrates FilterChain with episodes."""

    def test_list_int_updates_episode(self):
        """Filter returning List[int] updates no_static_frames and num_frames."""
        ep = _ep(st=0, ed=100)

        class KeepEvenFilter(BaseFilter):
            filter_type = "report"
            guarantees_sorted_unique_output = True

            def apply(self, episode, frame_indices=None):
                return list(range(0, episode.ed_frame, 2))

        chain = FilterChain([KeepEvenFilter()])
        result = _apply_filter_chain(chain, [ep])

        assert len(result) == 1
        assert result[0].no_static_frames == list(range(0, 100, 2))
        assert result[0].num_frames == 50
        # st_frame/ed_frame unchanged
        assert result[0].st_frame == 0
        assert result[0].ed_frame == 100

    def test_unknown_filter_output_is_validated(self):
        ep = _ep(st=0, ed=10)

        class UnorderedFilter(BaseFilter):
            filter_type = "report"

            def apply(self, episode, frame_indices=None):
                return [0, 2, 1]

        with pytest.raises(ValueError, match="strictly increasing"):
            _apply_filter_chain(FilterChain([UnorderedFilter()]), [ep])

    def test_empty_result_rejects_episode(self):
        """Filter returning empty list discards the episode."""
        ep = _ep(st=0, ed=100)

        class _LocalRejectAll(BaseFilter):
            filter_type = "report"
            def apply(self, episode, frame_indices=None):
                return []

        chain = FilterChain([_LocalRejectAll()])
        result = _apply_filter_chain(chain, [ep])
        assert result == []

    def test_multiple_episodes(self):
        """Filter chain processes multiple episodes, keeping/rejecting independently."""
        ep1 = _ep(path="/data/ep1", st=0, ed=50)
        ep2 = _ep(path="/data/ep2", st=0, ed=100)

        class RejectSmallFilter(BaseFilter):
            filter_type = "report"
            def apply(self, episode, frame_indices=None):
                if episode.ed_frame < 60:
                    return []
                return list(range(episode.st_frame, episode.ed_frame))

        chain = FilterChain([RejectSmallFilter()])
        result = _apply_filter_chain(chain, [ep1, ep2])

        assert len(result) == 1
        assert result[0].path == "/data/ep2"

    def test_action_filter_default_scope_skips_multimodal_episode(self):
        """Action-only defaults must not reject multimodal chunks."""
        ep = _ep(
            path="/data/mm/data.jsonl",
            st=0,
            ed=10,
            source_type="multimodal",
            episode_type="multimodal_pixmo",
        )
        f = StaticFrameFilter()

        with patch.object(f, "_load_action_array", side_effect=AssertionError):
            result = _apply_filter_chain(FilterChain([f]), [ep])

        assert len(result) == 1
        assert result[0].path == ep.path
        assert result[0].num_frames == 10
        assert result[0].no_static_frames == list(range(10))

    def test_window_margin_default_scope_skips_multimodal_episode(self):
        """WindowMarginFilter trims action frames but not independent QA/VQA samples."""
        action_ep = _ep(path="/data/action/ep0", st=0, ed=10, source_type="action")
        mm_ep = _ep(
            path="/data/mm/data.jsonl",
            st=0,
            ed=10,
            source_type="multimodal",
            episode_type="multimodal_pixmo",
        )
        chain = FilterChain([WindowMarginFilter(left_margin=2, right_margin=2)])

        result = _apply_filter_chain(chain, [action_ep, mm_ep])

        assert result[0].path == action_ep.path
        assert result[0].no_static_frames == list(range(2, 8))
        assert result[1].path == mm_ep.path
        assert result[1].no_static_frames == list(range(10))

    def test_process_pool_merges_multimodal_reports_once(self, tmp_path):
        samples = [
            {
                "image": [123],
                "text": [{"role": "user", "text": "<image> bad type"}],
            },
            {
                "image": [456],
                "text": [{"role": "user", "text": "<image> bad type"}],
            },
            {
                "image": [str(tmp_path / "missing_1.jpg")],
                "text": [{"role": "user", "text": "<image> missing"}],
            },
            {
                "image": [str(tmp_path / "missing_2.jpg")],
                "text": [{"role": "user", "text": "<image> missing"}],
            },
        ]
        jsonl_path = _write_indexed_jsonl_topic(tmp_path / "topic", samples)
        report_path = tmp_path / "bad.jsonl"
        summary_path = tmp_path / "summary.jsonl"
        chain = FilterChain([
            RejectFilter(
                multimodal={
                    "consistency": {
                        "enabled": True,
                        "report": {
                            "path": str(report_path),
                            "summary_path": str(summary_path),
                            "max_records_per_topic": 10,
                        },
                    }
                }
            )
        ])
        ep0 = _mm_jsonl_ep(jsonl_path, 2)
        ep1 = Episode(
            path=jsonl_path,
            num_frames=2,
            st_frame=0,
            ed_frame=2,
            length=2,
            episode_type="multimodal_pixmo",
            task_name="mm",
            source_type="multimodal",
            st_index=2,
            ed_index=4,
        )

        result = _apply_filter_chain(
            chain,
            [ep0, ep1],
            filter_workers=2,
            report_context={"topic_path": str(tmp_path / "topic")},
        )

        assert result == []
        records = [
            json.loads(line)
            for line in report_path.read_text(encoding="utf-8").splitlines()
        ]
        assert sorted(r["sample_idx"] for r in records) == [0, 1, 2, 3]
        summaries = summary_path.read_text(encoding="utf-8").splitlines()
        assert len(summaries) == 1
        summary = json.loads(summaries[0])
        assert summary["total_bad_samples"] == 4
        assert summary["stored_records"] == 4

    def test_default_filter_workers_is_serial(self, monkeypatch):
        """Library default should not fork filter worker processes."""
        monkeypatch.delenv("X2ROBOT_FILTER_WORKERS", raising=False)
        episodes = [
            _ep(path="/data/ep1", st=0, ed=10),
            _ep(path="/data/ep2", st=0, ed=10),
            _ep(path="/data/ep3", st=0, ed=10),
        ]

        class KeepAllFilter(BaseFilter):
            filter_type = "report"

            def apply(self, episode, frame_indices=None):
                return list(range(episode.st_frame, episode.ed_frame))

        chain = FilterChain([KeepAllFilter()])

        with patch("concurrent.futures.ProcessPoolExecutor") as pool_cls:
            result = _apply_filter_chain(chain, episodes)

        pool_cls.assert_not_called()
        assert [ep.path for ep in result] == [ep.path for ep in episodes]

    def test_filter_workers_config_overrides_env(self, monkeypatch, caplog):
        monkeypatch.setenv("X2ROBOT_FILTER_WORKERS", "8")

        with caplog.at_level("WARNING"):
            workers = _resolve_filter_workers({"filter_workers": 2})

        assert workers == 2
        assert "X2ROBOT_FILTER_WORKERS is deprecated" not in caplog.text

    def test_filter_workers_env_fallback_warns(self, monkeypatch, caplog):
        monkeypatch.setattr(
            "x2robot_dataset_v2.samplers.frame_index."
            "_filter_workers_env_warning_emitted",
            False,
        )
        monkeypatch.setenv("X2ROBOT_FILTER_WORKERS", "4")

        with caplog.at_level("WARNING"):
            workers = _resolve_filter_workers({})

        assert workers == 4
        assert "X2ROBOT_FILTER_WORKERS is deprecated" in caplog.text

    @pytest.mark.parametrize("value", [0, -1, "bad"])
    def test_filter_workers_rejects_invalid_config(self, value):
        with pytest.raises(ValueError, match="filter_workers"):
            _resolve_filter_workers({"filter_workers": value})

    def test_filter_chain_passed_to_buffer(self):
        """DataSource.from_config passes filter_chain through to FrameIndex."""
        from x2robot_dataset_v2.samplers.data_source import DataSource

        mock_chain = MagicMock()
        src_cfg = {"paths": [], "ratio": 0.5}

        with patch(
            "x2robot_dataset_v2.samplers.data_source.X2RobotFrameIndex.from_yaml"
        ) as mock_from_yaml:
            mock_from_yaml.return_value = MagicMock(total_frames=0)
            DataSource.from_config(
                name="test",
                source_config=src_cfg,
                filter_chain=mock_chain,
            )
            mock_from_yaml.assert_called_once()
            call_kwargs = mock_from_yaml.call_args
            assert call_kwargs.kwargs.get("filter_chain") is mock_chain


class TestStaticFrameFilterStatsCoverage:
    """Filter mirrors ActionProcessor: A scenario silent, B scenario warn/raise.

    Verifies the batched ``_compute_with_normalizer`` correctly threads
    ``key_present_mask`` into the normalizer for stats coverage validation,
    matching the behavior of ``ActionProcessor``.
    """

    def _stats_file(self, tmp_path):
        """ds_partial: only 'arm' covered; 'gripper' missing in stats."""
        stats = {
            "domain_x": {
                "arm": {"q001": [-1.0] * 3, "delta_001": [2.0] * 3},
            }
        }
        p = tmp_path / "stats.json"
        p.write_text(json.dumps(stats))
        return str(p)

    def _filter(self, stats_file, strict_stats=False):
        return StaticFrameFilter(
            mode="strict",
            threshold=0.004,
            normalizer_config={
                "stats_file": stats_file,
                "min_key": "q001",
                "delta_key": "delta_001",
                "strict_stats": strict_stats,
            },
            action_keys={"arm": 3, "gripper": 1},
        )

    def test_a_scenario_padded_silent(self, tmp_path, caplog):
        """gripper key absent from action_data → mask=False → silent."""
        f = self._filter(self._stats_file(tmp_path), strict_stats=False)
        ep = _ep(st=0, ed=10, no_static_frames=None)
        # Only 'arm' returned; 'gripper' will be NaN-padded by the filter.
        action_data = {"arm": np.linspace(0, 1, 30).reshape(10, 3)}
        with caplog.at_level("WARNING"):
            with patch.object(f, "_load_keyed_action_data", return_value=action_data):
                f.apply(ep)
        assert "Normalizer stats missing" not in caplog.text

    def test_b_scenario_real_data_warns(self, tmp_path, caplog):
        """Both keys have real data; gripper missing in stats → WARNING."""
        f = self._filter(self._stats_file(tmp_path), strict_stats=False)
        ep = _ep(st=0, ed=10, no_static_frames=None)
        action_data = {
            "arm": np.linspace(0, 1, 30).reshape(10, 3),
            "gripper": np.linspace(0, 1, 10).reshape(10, 1),
        }
        with caplog.at_level("WARNING"):
            with patch.object(f, "_load_keyed_action_data", return_value=action_data):
                f.apply(ep)
        assert "Normalizer stats missing on REAL" in caplog.text
        assert "gripper" in caplog.text

    def test_b_scenario_real_data_raises_strict(self, tmp_path):
        """strict_stats=True: gripper has real data + missing stats → KeyError."""
        f = self._filter(self._stats_file(tmp_path), strict_stats=True)
        ep = _ep(st=0, ed=10, no_static_frames=None)
        action_data = {
            "arm": np.linspace(0, 1, 30).reshape(10, 3),
            "gripper": np.linspace(0, 1, 10).reshape(10, 1),
        }
        with patch.object(f, "_load_keyed_action_data", return_value=action_data):
            with pytest.raises(KeyError, match="gripper"):
                f.apply(ep)

    def test_validation_cached_across_frames(self, tmp_path, caplog):
        """Per-frame normalize loop is now batched; validation runs once."""
        f = self._filter(self._stats_file(tmp_path), strict_stats=False)
        ep = _ep(st=0, ed=50, no_static_frames=None)
        action_data = {
            "arm": np.linspace(0, 1, 150).reshape(50, 3),
            "gripper": np.linspace(0, 1, 50).reshape(50, 1),
        }
        with caplog.at_level("WARNING"):
            with patch.object(f, "_load_keyed_action_data", return_value=action_data):
                f.apply(ep)
        # 1 warning total, even with 50 candidate frames.
        assert caplog.text.count("Normalizer stats missing on REAL") == 1


class TestStaticFrameFilterBatchingEquivalence:
    """The batched ``_compute_with_normalizer`` must produce the same kept-frame
    list as a hypothetical per-frame implementation.  We reconstruct the
    per-frame logic inline and compare end-to-end output."""

    def _stats_file(self, tmp_path):
        stats = {
            "domain_x": {
                "arm":     {"q001": [-1.0] * 3, "delta_001": [2.0] * 3},
                "gripper": {"q001": [0.0] * 1,  "delta_001": [1.0] * 1},
            }
        }
        p = tmp_path / "stats.json"
        p.write_text(json.dumps(stats))
        return str(p)

    def test_batched_matches_per_frame_reference(self, tmp_path):
        """Compare batched output against a per-frame reference computation."""
        from x2robot_dataset_v2.common.normalizer import build_action_normalizer

        stats_path = self._stats_file(tmp_path)
        f = StaticFrameFilter(
            mode="strict",
            threshold=0.05,
            keep_tail_ratio=0.0,
            normalizer_config={
                "stats_file": stats_path,
                "min_key": "q001",
                "delta_key": "delta_001",
            },
            action_keys={"arm": 3, "gripper": 1},
        )

        # Build a reproducible action_data with both real keys.
        rng = np.random.default_rng(0)
        action_data = {
            "arm":     rng.uniform(-1, 1, size=(40, 3)),
            "gripper": rng.uniform(0, 1, size=(40, 1)),
        }
        ep = _ep(st=0, ed=40, no_static_frames=None)

        with patch.object(f, "_load_keyed_action_data", return_value=action_data):
            batched_kept = f.apply(ep)

        # Reference: per-frame normalize using a fresh normalizer.
        ref_norm = build_action_normalizer(
            {
                "stats_file": stats_path,
                "min_key": "q001",
                "delta_key": "delta_001",
            },
            key_dims={"arm": 3, "gripper": 1},
        )
        ref_actions = []
        for frame_idx in range(40):
            action_st = min(frame_idx + 1, 39)
            slices = [
                action_data["arm"][action_st: action_st + 1],
                action_data["gripper"][action_st: action_st + 1],
            ]
            raw = np.concatenate(slices, axis=1)
            nan_mask = np.isnan(raw)
            clean = raw.copy()
            clean[nan_mask] = 0.0
            norm = ref_norm.normalize(clean, ["arm", "gripper"], "domain_x")
            norm[nan_mask] = 0.0
            ref_actions.append(norm.squeeze(0))

        # Re-run the greedy_select with the reference per-frame outputs.
        ref_kept, _ = f._greedy_select(list(range(40)), ref_actions, ep)

        assert batched_kept == ref_kept


class TestActionFilterConfigValidation:

    def test_matching_velocity_use_globals_passes(self):
        from x2robot_dataset_v2.datasets.config_validation import (
            validate_action_filter_consistency,
        )

        cfg = {
            "globals": {
                "action_derivations": {
                    "velocity_decomposed": {
                        "enabled": True,
                        "compute_from": "car_pose",
                    }
                }
            },
            "processors": {
                "action": {
                    "type": "default",
                    "params": {
                        "use_globals": {
                            "compute_velocity_decomposed": (
                                "action_derivations.velocity_decomposed"
                            )
                        }
                    },
                }
            },
            "filters": [
                {
                    "type": "static_frame",
                    "params": {
                        "use_globals": {
                            "compute_velocity_decomposed": (
                                "action_derivations.velocity_decomposed"
                            )
                        },
                        "action_keys": {"velocity_decomposed": 3},
                    },
                }
            ],
        }

        validate_action_filter_consistency(cfg)

    def test_static_filter_velocity_key_requires_velocity_config(self):
        from x2robot_dataset_v2.datasets.config_validation import (
            validate_action_filter_consistency,
        )

        cfg = {
            "processors": {
                "action": {
                    "type": "default",
                    "params": {"compute_velocity_decomposed": True},
                }
            },
            "filters": [
                {
                    "type": "static_frame",
                    "params": {"action_keys": {"velocity_decomposed": 3}},
                }
            ],
        }

        with pytest.raises(ValueError, match="velocity_decomposed"):
            validate_action_filter_consistency(cfg)

    def test_mismatched_action_filter_velocity_configs_raise(self):
        from x2robot_dataset_v2.datasets.config_validation import (
            validate_action_filter_consistency,
        )

        cfg = {
            "processors": {
                "action": {
                    "type": "default",
                    "params": {
                        "compute_velocity_decomposed": {
                            "enabled": True,
                            "compute_from": "car_pose",
                        }
                    },
                }
            },
            "filters": [
                {
                    "type": "static_frame",
                    "params": {
                        "compute_velocity_decomposed": {
                            "enabled": True,
                            "compute_from": "other_pose",
                        },
                        "action_keys": {"velocity_decomposed": 3},
                    },
                }
            ],
        }

        with pytest.raises(ValueError, match="different"):
            validate_action_filter_consistency(cfg)


class TestFrameAlignmentBackend:
    """``frame_alignment_backend``: ffprobe (default) vs torchcodec (v1 parity)."""

    @staticmethod
    def _aligned_ep(tmp):
        ep_path = os.path.join(tmp, "topic", "ep0")
        os.makedirs(ep_path, exist_ok=True)
        _placeholder_mp4(os.path.join(ep_path, "faceImg.mp4"))
        return _ep(path=ep_path, st=0, ed=100, cam_mapping={"faceImg": "front"})

    def test_invalid_backend_raises(self):
        with pytest.raises(ValueError, match="frame_alignment_backend"):
            RejectFilter(frame_alignment_backend="opencv")

    def test_torchcodec_match_passes_without_touching_ffprobe(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep = self._aligned_ep(tmp)
            with patch(
                "x2robot_dataset_v2.filters.reject_filter.probe_frame_count_torchcodec",
                return_value=100,
            ), patch(
                "x2robot_dataset_v2.filters.reject_filter.probe_frame_count",
                side_effect=AssertionError("ffprobe backend must not be called"),
            ):
                f = RejectFilter(
                    check_frame_alignment=True,
                    check_metadata_frame_alignment=False,
                    frame_alignment_backend="torchcodec",
                )
                assert f.apply(ep) == list(range(100))

    def test_torchcodec_mismatch_rejects(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep = self._aligned_ep(tmp)
            with patch(
                "x2robot_dataset_v2.filters.reject_filter.probe_frame_count_torchcodec",
                return_value=42,
            ):
                f = RejectFilter(
                    check_frame_alignment=True,
                    check_metadata_frame_alignment=False,
                    frame_alignment_backend="torchcodec",
                )
                assert f.apply(ep) == []

    def test_torchcodec_probe_error_rejects(self):
        from x2robot_dataset_v2.filters._torchcodec_probe import (
            TorchcodecProbeError,
        )

        with tempfile.TemporaryDirectory() as tmp:
            ep = self._aligned_ep(tmp)
            with patch(
                "x2robot_dataset_v2.filters.reject_filter.probe_frame_count_torchcodec",
                side_effect=TorchcodecProbeError("boom"),
            ):
                f = RejectFilter(
                    check_frame_alignment=True,
                    check_metadata_frame_alignment=False,
                    frame_alignment_backend="torchcodec",
                )
                assert f.apply(ep) == []

    def test_default_backend_absent_from_cache_key(self):
        # Pre-existing reject chains (all ffprobe) must keep their cache keys.
        default_params = RejectFilter().to_config().get("params", {})
        assert "frame_alignment_backend" not in default_params

        tc = RejectFilter(frame_alignment_backend="torchcodec").to_config()
        assert tc["params"]["frame_alignment_backend"] == "torchcodec"
