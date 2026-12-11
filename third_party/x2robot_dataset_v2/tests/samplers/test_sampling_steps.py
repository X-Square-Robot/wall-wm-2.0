"""Tests for SamplerContext."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pytest

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.samplers.data_source import DataSource
from x2robot_dataset_v2.samplers.frame_index import X2RobotFrameIndex
from x2robot_dataset_v2.samplers.frame_sampler import (
    SamplerContext,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ep(
    path: str = "/data/ep0",
    st: int = 0,
    ed: int = 100,
    task_name: str = "others",
    cam_mapping: Optional[dict] = None,
) -> Episode:
    return Episode(
        path=path,
        num_frames=ed - st,
        st_frame=st,
        ed_frame=ed,
        length=ed,
        episode_type="domain_x",
        task_name=task_name,
        cam_mapping=cam_mapping or {"cam0": "cam0"},
    )


def _make_sources_and_context(
    source_specs: List[dict],
) -> tuple:
    """Create sources and SamplerContext from spec dicts.

    Each spec: {"name": str, "episodes": [Episode, ...]}
    Returns (sources, context, offsets).
    """
    sources = []
    for spec in source_specs:
        fi = X2RobotFrameIndex(spec["episodes"])
        src = DataSource(
            name=spec["name"],
            frame_index=fi,
        )
        sources.append(src)

    offsets = [0]
    for src in sources:
        offsets.append(offsets[-1] + src.total_frames)

    ctx = SamplerContext(sources=sources, offsets=offsets)
    return sources, ctx, offsets


# ---------------------------------------------------------------------------
# SamplerContext tests
# ---------------------------------------------------------------------------


class TestSamplerContext:

    def setup_method(self):
        eps_a = [
            _ep("/data/a/ep0", st=0, ed=10, task_name="pick"),
            _ep("/data/a/ep1", st=0, ed=20, task_name="place"),
        ]
        eps_b = [
            _ep("/data/b/ep0", st=0, ed=30, task_name="pour"),
        ]
        self.sources, self.ctx, self.offsets = _make_sources_and_context([
            {"name": "buf_a", "episodes": eps_a},
            {"name": "buf_b", "episodes": eps_b},
        ])
        # buf_a: indices [0, 30)  (10 + 20 frames)
        # buf_b: indices [30, 60)  (30 frames)

    def test_get_buffer_index(self):
        assert self.ctx.get_source_index(0) == 0   # buf_a
        assert self.ctx.get_source_index(29) == 0   # buf_a (last)
        assert self.ctx.get_source_index(30) == 1   # buf_b (first)
        assert self.ctx.get_source_index(59) == 1   # buf_b (last)

    def test_get_buffer_index_out_of_range(self):
        with pytest.raises(IndexError):
            self.ctx.get_source_index(60)

    def test_get_buffer_name(self):
        assert self.ctx.get_source_name(5) == "buf_a"
        assert self.ctx.get_source_name(35) == "buf_b"

    def test_resolve_episode(self):
        # Index 0 -> buf_a, ep0, local 0
        ep, local = self.ctx.resolve_episode(0)
        assert ep.path == "/data/a/ep0"
        assert local == 0

        # Index 15 -> buf_a, ep1, local 5  (ep0 has 10 frames, 15-10=5)
        ep, local = self.ctx.resolve_episode(15)
        assert ep.path == "/data/a/ep1"
        assert local == 5

        # Index 30 -> buf_b, ep0, local 0
        ep, local = self.ctx.resolve_episode(30)
        assert ep.path == "/data/b/ep0"
        assert local == 0

    def test_get_task_name(self):
        assert self.ctx.get_task_name(5) == "pick"    # buf_a, ep0
        assert self.ctx.get_task_name(15) == "place"   # buf_a, ep1
        assert self.ctx.get_task_name(40) == "pour"    # buf_b, ep0

    def test_count_frames_by_task(self):
        indices = list(range(60))
        counts = self.ctx.count_frames_by_task(indices)
        assert counts["pick"] == 10
        assert counts["place"] == 20
        assert counts["pour"] == 30

    def test_count_frames_by_task_with_buffer_filter(self):
        indices = list(range(60))
        counts = self.ctx.count_frames_by_task(indices, source_name="buf_a")
        assert counts["pick"] == 10
        assert counts["place"] == 20
        assert "pour" not in counts

    def test_partition_by_task(self):
        indices = list(range(60))
        groups = self.ctx.partition_by_task(indices)
        assert len(groups["pick"]) == 10
        assert len(groups["place"]) == 20
        assert len(groups["pour"]) == 30

    def test_partition_by_task_with_buffer_filter(self):
        indices = list(range(60))
        groups = self.ctx.partition_by_task(indices, source_name="buf_b")
        assert "pour" in groups
        assert "pick" not in groups
