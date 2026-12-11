"""Tests for per-source processor routing and multimodal data support.

Covers:
- DataSource source_type fields
- Multimodal episode discovery (frame_index._discover_multimodal_episodes)
- Per-source processor routing in __getitem__
- MixedEpilogueProcessor split-route-merge
- process_dialogue utility
- process_grounding_points utility
"""

from __future__ import annotations

import json
import os
import random
import struct
import tempfile
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
import torch
from PIL import Image

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.samplers.data_source import DataSource
from x2robot_dataset_v2.samplers.frame_index import X2RobotFrameIndex


# ======================================================================
# Fixtures
# ======================================================================

def _make_episodes(n: int, episode_type: str = "domain_x", **kwargs) -> List[Episode]:
    """Create N dummy episodes."""
    eps = []
    for i in range(n):
        eps.append(Episode(
            path=f"/data/topic/ep_{i}",
            num_frames=10,
            st_frame=0,
            ed_frame=10,
            length=10,
            episode_type=episode_type,
            task_name="test_task",
            **kwargs,
        ))
    return eps


def _make_multimodal_episodes(n: int, **kwargs) -> List[Episode]:
    return _make_episodes(
        n, episode_type="x2_multimodal",
        img_path="/data/images.zip",
        st_index=0,
        ed_index=10,
        **kwargs,
    )


def _make_source(name: str, episodes: List[Episode], **kwargs) -> DataSource:
    fi = X2RobotFrameIndex(episodes)
    return DataSource(name=name, frame_index=fi, **kwargs)


def _write_indexed_jsonl_topic(root, samples: List[Dict[str, Any]]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    jsonl_path = root / "data.jsonl"
    index_path = root / "data.index"
    offsets = []
    with jsonl_path.open("wb") as f:
        for sample in samples:
            offsets.append(f.tell())
            line = json.dumps(sample, ensure_ascii=False).encode("utf-8") + b"\n"
            f.write(line)
    with index_path.open("wb") as f:
        for offset in offsets:
            f.write(struct.pack("<Q", offset))
    (root / "manifest.json").write_text(json.dumps({
        "schema_version": 1,
        "jsonl_file": str(jsonl_path),
        "index_file": str(index_path),
        "num_samples": len(samples),
    }))


# ======================================================================
# DataSource tests
# ======================================================================

class TestDataSourceFields:
    """Test that DataSource has the correct per-source fields."""

    def test_default_processors_are_undeclared(self):
        src = _make_source("action", _make_episodes(1))
        assert src.source_type == "action"
        assert not src.is_multimodal
        # Default: undeclared — will inherit global at resolve time
        assert src.get_processor("text_processor") is None
        assert src.get_processor("vision_processor") is None
        assert src.get_processor("action_processor") is None
        assert src.get_processor("epilogue_processor") is None
        # Undeclared processors should inherit global fallback
        global_ap = object()
        assert src.resolve_processor("action_processor", global_ap) is global_ap

    def test_multimodal_source_type(self):
        src = _make_source(
            "mm", _make_multimodal_episodes(1),
            source_type="multimodal",
        )
        assert src.source_type == "multimodal"
        assert src.is_multimodal

    def test_state_dict_roundtrip(self):
        src = _make_source(
            "mm", _make_multimodal_episodes(1),
            source_type="multimodal",
        )
        state = src.state_dict()
        assert state["source_type"] == "multimodal"

        restored = DataSource.from_state_dict(state)
        assert restored.source_type == "multimodal"
        assert restored.name == "mm"

    def test_backward_compat_no_source_type(self):
        """Old state dicts without source_type should default to 'action'."""
        src = _make_source("old", _make_episodes(1))
        state = src.state_dict()
        del state["source_type"]
        restored = DataSource.from_state_dict(state)
        assert restored.source_type == "action"


class TestResolveProcessor:
    """Test the sentinel / anti-define / local-priority resolution."""

    def test_unset_inherits_global(self):
        """_UNSET (not declared) → inherits global fallback."""
        src = _make_source("s", _make_episodes(1))
        global_ap = object()  # dummy global processor
        resolved = src.resolve_processor("action_processor", global_ap)
        assert resolved is global_ap

    def test_unset_with_no_global_returns_none(self):
        """_UNSET + no global → None."""
        src = _make_source("s", _make_episodes(1))
        resolved = src.resolve_processor("action_processor", None)
        assert resolved is None

    def test_anti_define_blocks_global(self):
        """Explicitly set to None (anti-define) → blocks global inheritance."""
        src = _make_source("s", _make_episodes(1), action_processor=None)
        global_ap = object()
        resolved = src.resolve_processor("action_processor", global_ap)
        assert resolved is None

    def test_local_instance_overrides_global(self):
        """Local instance → takes priority over global."""
        local_tp = object()
        src = _make_source("s", _make_episodes(1), text_processor=local_tp)
        global_tp = object()
        resolved = src.resolve_processor("text_processor", global_tp)
        assert resolved is local_tp

    def test_setter_updates_value(self):
        """Setting a processor via set_processor updates the resolved value."""
        src = _make_source("s", _make_episodes(1))
        assert src.resolve_processor("action_processor", "global") == "global"

        # Anti-define via setter
        src.set_processor("action_processor", None)
        assert src.resolve_processor("action_processor", "global") is None

        # Override via setter
        local = object()
        src.set_processor("action_processor", local)
        assert src.resolve_processor("action_processor", "global") is local


# ======================================================================
# Multimodal episode discovery tests
# ======================================================================

class TestMultimodalEpisodeDiscovery:
    """Test _discover_multimodal_episodes."""

    def test_basic_chunking(self, tmp_path):
        """data.json with 1200 items, chunk_size=500 → 3 physical chunks."""
        from x2robot_dataset_v2.samplers.frame_index import _discover_multimodal_episodes

        data = [{"text": [{"role": "user", "text": f"q{i}"}], "image": []} for i in range(1200)]
        data_dir = tmp_path / "topic"
        data_dir.mkdir()
        (data_dir / "data.json").write_text(json.dumps(data))
        (data_dir / "images").mkdir()

        chunks = _discover_multimodal_episodes(
            str(data_dir), "x2_multimodal", chunk_size=500
        )

        # 1200 items / 500 = 2 full + 1 partial physical chunks
        assert len(chunks) == 3
        assert chunks[0]["st_index"] == 0
        assert chunks[0]["ed_index"] == 500
        assert chunks[0]["num_frames"] == 500
        assert chunks[1]["st_index"] == 500
        assert chunks[1]["ed_index"] == 1000
        assert chunks[2]["st_index"] == 1000
        assert chunks[2]["ed_index"] == 1200
        assert chunks[2]["num_frames"] == 200

        # All should have correct episode_type
        for c in chunks:
            assert c["episode_type"] == "x2_multimodal"
            assert c["source_type"] == "multimodal"

    def test_missing_data_json(self, tmp_path):
        """Missing data.json should return empty list."""
        from x2robot_dataset_v2.samplers.frame_index import _discover_multimodal_episodes

        chunks = _discover_multimodal_episodes(
            str(tmp_path), "x2_multimodal"
        )
        assert chunks == []

    def test_img_path_format(self, tmp_path):
        """img_path should follow the image_XXXX.zip naming convention."""
        from x2robot_dataset_v2.samplers.frame_index import _discover_multimodal_episodes

        data = [{"text": [], "image": []} for _ in range(1100)]
        data_dir = tmp_path / "topic"
        data_dir.mkdir()
        (data_dir / "data.json").write_text(json.dumps(data))

        chunks = _discover_multimodal_episodes(
            str(data_dir), "x2_multimodal", chunk_size=500
        )

        assert "image_0000.zip" in chunks[0]["img_path"]
        assert "image_0001.zip" in chunks[1]["img_path"]
        assert "image_0002.zip" in chunks[2]["img_path"]

    def test_indexed_jsonl_chunking(self, tmp_path):
        """data.jsonl + data.index should create logical chunks."""
        from x2robot_dataset_v2.samplers.frame_index import _discover_multimodal_episodes

        data_dir = tmp_path / "jsonl_topic"
        samples = [{"text": [], "image": []} for _ in range(5)]
        _write_indexed_jsonl_topic(data_dir, samples)

        chunks = _discover_multimodal_episodes(
            str(data_dir), "multimodal_pixmo", chunk_size=2
        )

        assert len(chunks) == 3
        assert chunks[0]["path"] == str(data_dir / "data.jsonl")
        assert "img_path" not in chunks[0]
        assert chunks[0]["st_index"] == 0
        assert chunks[0]["ed_index"] == 2
        assert chunks[1]["st_index"] == 2
        assert chunks[1]["ed_index"] == 4
        assert chunks[2]["st_index"] == 4
        assert chunks[2]["ed_index"] == 5


class TestIndexedJsonlMultimodal:
    def test_reader_random_access(self, tmp_path):
        from x2robot_dataset_v2.readers.multimodal_jsonl_reader import (
            get_indexed_jsonl_sample_count,
            load_indexed_jsonl_item,
            load_jsonl_image,
        )

        image_path = tmp_path / "image.jpg"
        Image.new("RGB", (16, 12), color=(10, 20, 30)).save(image_path)
        topic = tmp_path / "topic"
        _write_indexed_jsonl_topic(
            topic,
            [
                {"image": [str(image_path)], "text": [{"role": "user", "text": "a"}]},
                {"image": [str(image_path)], "text": [{"role": "user", "text": "b"}]},
            ],
        )

        assert get_indexed_jsonl_sample_count(str(topic)) == 2
        item = load_indexed_jsonl_item(str(topic / "data.jsonl"), 1)
        assert item["text"][0]["text"] == "b"
        img = load_jsonl_image(item["image"][0], str(topic / "data.jsonl"))
        assert img.size == (16, 12)

    def test_processors_load_jsonl_sample(self, tmp_path):
        from x2robot_dataset_v2.processors.text import TextProcessor
        from x2robot_dataset_v2.processors.vision import MultimodalJsonlVisionProcessor

        image_path = tmp_path / "image.jpg"
        Image.new("RGB", (20, 14), color=(30, 40, 50)).save(image_path)
        topic = tmp_path / "topic"
        _write_indexed_jsonl_topic(
            topic,
            [{
                "image": [str(image_path)],
                "text": [
                    {"role": "user", "text": "<image>\nWhere is the point?"},
                    {"role": "assistant", "text": "<point>1,2</point>"},
                ],
            }],
        )
        ep = Episode(
            path=str(topic / "data.jsonl"),
            num_frames=1,
            st_frame=0,
            ed_frame=1,
            length=1,
            episode_type="multimodal_pixmo",
            st_index=0,
            ed_index=1,
        )

        vision = MultimodalJsonlVisionProcessor(resolution={"multi_modal": 56})
        text = TextProcessor.from_config({"type": "multimodal_jsonl"})
        data = {
            "_episode": ep,
            "_frame_local_idx": 0,
            "_is_train": False,
            "_rng": random.Random(0),
        }
        data = vision(data)
        data = text(data)

        assert data["frame_idx"] == 0
        assert len(data["image_observations"]) == 1
        assert len(data["image_observations"][0]) == 1
        assert "<|vision_start|><|image_pad|><|vision_end|>" in data["prefix_text"]
        assert data["_expected_image_count"] == 1

    def test_jsonl_text_processor_normalizes_conversations_schema(self, tmp_path):
        from x2robot_dataset_v2.processors.text import TextProcessor

        image_path = tmp_path / "image.jpg"
        Image.new("RGB", (16, 16), color=(30, 40, 50)).save(image_path)
        topic = tmp_path / "topic"
        _write_indexed_jsonl_topic(
            topic,
            [{
                "image": [str(image_path)],
                "conversations": [
                    {"from": "human", "value": "<image> what is shown?"},
                    {"from": "gpt", "value": "a small object"},
                ],
            }],
        )
        ep = Episode(
            path=str(topic / "data.jsonl"),
            num_frames=1,
            st_frame=0,
            ed_frame=1,
            length=1,
            episode_type="multimodal_pixmo",
            st_index=0,
            ed_index=1,
        )

        data = TextProcessor.from_config({"type": "multimodal_jsonl"})({
            "_episode": ep,
            "_frame_local_idx": 0,
            "_is_train": False,
            "_rng": random.Random(0),
        })

        assert "<|vision_start|><|image_pad|><|vision_end|>" in data["prefix_text"]
        assert "what is shown" in data["prefix_text"]
        assert "a small object" in data["prefix_text"]
        assert data["_expected_image_count"] == 1

    def test_jsonl_text_processor_normalizes_role_content_schema(self, tmp_path):
        from x2robot_dataset_v2.processors.text import TextProcessor

        image_path = tmp_path / "image.jpg"
        Image.new("RGB", (16, 16), color=(30, 40, 50)).save(image_path)
        topic = tmp_path / "topic"
        _write_indexed_jsonl_topic(
            topic,
            [{
                "image": [str(image_path)],
                "text": [
                    {"role": "user", "content": "<image> describe it"},
                    {"role": "assistant", "content": "done"},
                ],
            }],
        )
        ep = Episode(
            path=str(topic / "data.jsonl"),
            num_frames=1,
            st_frame=0,
            ed_frame=1,
            length=1,
            episode_type="multimodal_pixmo",
            st_index=0,
            ed_index=1,
        )

        data = TextProcessor.from_config({"type": "multimodal_jsonl"})({
            "_episode": ep,
            "_frame_local_idx": 0,
            "_is_train": False,
            "_rng": random.Random(0),
        })

        assert "<|vision_start|><|image_pad|><|vision_end|>" in data["prefix_text"]
        assert "describe it" in data["prefix_text"]
        assert "done" in data["prefix_text"]
        assert data["_expected_image_count"] == 1

    def test_jsonl_text_processor_skips_empty_primary_dialogue_key(self, tmp_path):
        from x2robot_dataset_v2.processors.text import TextProcessor

        image_path = tmp_path / "image.jpg"
        Image.new("RGB", (16, 16), color=(30, 40, 50)).save(image_path)
        topic = tmp_path / "topic"
        _write_indexed_jsonl_topic(
            topic,
            [{
                "image": [str(image_path)],
                "text": [],
                "conversations": [
                    {"from": "human", "value": "<image> fallback question"},
                    {"from": "gpt", "value": "fallback answer"},
                ],
            }],
        )
        ep = Episode(
            path=str(topic / "data.jsonl"),
            num_frames=1,
            st_frame=0,
            ed_frame=1,
            length=1,
            episode_type="multimodal_pixmo",
            st_index=0,
            ed_index=1,
        )

        data = TextProcessor.from_config({"type": "multimodal_jsonl"})({
            "_episode": ep,
            "_frame_local_idx": 0,
            "_is_train": False,
            "_rng": random.Random(0),
        })

        assert "fallback question" in data["prefix_text"]
        assert "fallback answer" in data["prefix_text"]
        assert data["_expected_image_count"] == 1

    def test_jsonl_vision_processor_treats_blank_image_as_qa(self, tmp_path):
        from x2robot_dataset_v2.processors.text import TextProcessor
        from x2robot_dataset_v2.processors.vision import MultimodalJsonlVisionProcessor

        topic = tmp_path / "topic"
        _write_indexed_jsonl_topic(
            topic,
            [{
                "image": "",
                "text": [
                    {"role": "user", "text": "Plain QA question"},
                    {"role": "assistant", "text": "Plain QA answer"},
                ],
            }],
        )
        ep = Episode(
            path=str(topic / "data.jsonl"),
            num_frames=1,
            st_frame=0,
            ed_frame=1,
            length=1,
            episode_type="x2_multimodal",
            st_index=0,
            ed_index=1,
        )

        data = {
            "_episode": ep,
            "_frame_local_idx": 0,
            "_is_train": False,
            "_rng": random.Random(0),
        }
        data = MultimodalJsonlVisionProcessor(resolution={"multi_modal": 56})(data)
        data = TextProcessor.from_config({"type": "multimodal_jsonl"})(data)

        assert data["image_observations"] == []
        assert "_expected_image_count" not in data
        assert "<|image_pad|>" not in data["prefix_text"]

    def test_dataset_from_config_jsonl_source(self, tmp_path):
        from x2robot_dataset_v2.datasets.x2robot_dataset import X2RobotDataset

        image_path = tmp_path / "image.jpg"
        Image.new("RGB", (20, 14), color=(30, 40, 50)).save(image_path)
        topic = tmp_path / "topic"
        _write_indexed_jsonl_topic(
            topic,
            [
                {
                    "image": [str(image_path)],
                    "text": [
                        {"role": "user", "text": "<image>\nquestion"},
                        {"role": "assistant", "text": "answer"},
                    ],
                },
                {
                    "image": [str(image_path)],
                    "text": [
                        {"role": "user", "text": "<image>\nquestion2"},
                        {"role": "assistant", "text": "answer2"},
                    ],
                },
            ],
        )
        cfg = {
            "dataset": {
                "train_test_split": 1.0,
                "sampler": {"type": "default", "batch_size": 1, "seed": 0},
                "pipeline": ["vision", "text", "metadata"],
                "processors": {},
                "sources": [{
                    "name": "pixmo",
                    "source_type": "multimodal",
                    "processors": {
                        "vision": {
                            "type": "multimodal_jsonl",
                            "params": {"resolution": {"multi_modal": 56}},
                        },
                        "text": {"type": "multimodal_jsonl"},
                    },
                    "paths": [{
                        "path": str(topic),
                        "episode_type": "multimodal_pixmo",
                        "task_name": "pixmo",
                        "multimodal_chunk_size": 2,
                    }],
                }],
            }
        }

        dataset, sampler = X2RobotDataset.from_config(cfg)
        assert len(dataset) == 2
        assert len(sampler) == 2
        sample = dataset[0]
        assert sample["dataset_name"] == "multimodal_pixmo"
        assert len(sample["image_observations"]) == 1
        assert "prefix_text" in sample


# ======================================================================
# Frame index routing test (multimodal detection in from_yaml)
# ======================================================================

class TestFrameIndexMultimodalRouting:
    """Test that from_yaml routes multimodal episode_types correctly."""

    def test_multimodal_episode_type_in_config(self, tmp_path):
        """When episode_type is a multimodal type, should use multimodal discovery."""
        # Create multimodal data structure
        data_dir = tmp_path / "mm_topic"
        data_dir.mkdir()
        data = [{"text": [{"role": "user", "text": "hi"}], "image": ["a.jpg"]} for _ in range(50)]
        (data_dir / "data.json").write_text(json.dumps(data))
        (data_dir / "images").mkdir()

        config_paths = [{
            "path": str(data_dir),
            "episode_type": "x2_multimodal",
            "task_name": "mm_task",
        }]

        fi = X2RobotFrameIndex.from_yaml(
            config_paths=config_paths,
            split="train",
            data_config={"train_test_split": 1.0, "multimodal_chunk_size": 50},
        )

        # Should have discovered episodes
        assert fi.total_frames > 0
        for ep in fi.episodes:
            assert ep.episode_type == "x2_multimodal"
            assert ep.source_type == "multimodal"


# ======================================================================
# process_dialogue tests
# ======================================================================

class TestProcessDialogue:
    """Test multimodal dialogue processing."""

    def test_grounding_detection(self):
        from x2robot_dataset_v2.utils.multimodal_utils import process_dialogue

        dialogues = [
            {"role": "user", "text": "<image><LEFT_GROUNDING>"},
            {"role": "assistant", "text": "<point>[100, 200]</point>"},
        ]
        result = process_dialogue(dialogues, seed=42)
        assert len(result) == 2
        # User text should be replaced with template
        assert "<LEFT_GROUNDING>" not in result[0]["text"]
        assert "<image>" in result[0]["text"]
        # Assistant should have only the point
        assert "<point>" in result[1]["text"]

    def test_traj_detection(self):
        from x2robot_dataset_v2.utils.multimodal_utils import process_dialogue

        pts = "".join(f"<point>[{i*10}, {i*20}]</point>" for i in range(5))
        dialogues = [
            {"role": "user", "text": "<image>Pick the cup. <LEFT_TRAJ>"},
            {"role": "assistant", "text": pts},
        ]
        result = process_dialogue(dialogues, seed=42)
        assert "<LEFT_TRAJ>" not in result[0]["text"]
        assert "trajectory" in result[0]["text"].lower()
        assert result[0]["text"].count("<image>") == 1

    def test_traj_detection_does_not_duplicate_prefixed_images(self):
        from x2robot_dataset_v2.utils.multimodal_utils import process_dialogue

        pts = "".join(f"<point>[{i*10}, {i*20}]</point>" for i in range(5))
        dialogues = [
            {"role": "user", "text": "<image><image><image>Current instruction: <RIGHT_TRAJ>"},
            {"role": "assistant", "text": pts},
        ]
        result = process_dialogue(dialogues, seed=42)
        assert result[0]["text"].count("<image>") == 3

    def test_2dpoint_detection(self):
        from x2robot_dataset_v2.utils.multimodal_utils import process_dialogue

        dialogues = [
            {"role": "user", "text": "<image> plate <2dpoint_question>"},
            {"role": "assistant", "text": "<point>[205, 385]</point>"},
        ]
        result = process_dialogue(dialogues, seed=42)
        assert "<2dpoint_question>" not in result[0]["text"]
        assert "plate" in result[0]["text"]

    def test_bbox_detection(self):
        from x2robot_dataset_v2.utils.multimodal_utils import process_dialogue

        dialogues = [
            {"role": "user", "text": "<image> block <bbox_question>"},
            {"role": "assistant", "text": "<bbox>[10, 20, 30, 40]</bbox>"},
        ]
        result = process_dialogue(dialogues, seed=42)
        assert "<bbox_question>" not in result[0]["text"]
        # bbox should be replaced with box
        assert "<box>" in result[1]["text"]
        assert "</box>" in result[1]["text"]

    def test_caption_detection(self):
        from x2robot_dataset_v2.utils.multimodal_utils import process_dialogue

        dialogues = [
            {"role": "user", "text": "<caption_question>"},
            {"role": "assistant", "text": "A robot picking up a block."},
        ]
        result = process_dialogue(dialogues, seed=42)
        assert "<caption_question>" not in result[0]["text"]
        assert result[1]["text"] == "A robot picking up a block."

    def test_next_action_detection(self):
        from x2robot_dataset_v2.utils.multimodal_utils import process_dialogue

        dialogues = [
            {"role": "user", "text": "Current instruction: Pick up the cup. <next_action_question>"},
            {"role": "assistant", "text": "Move the gripper to the cup."},
        ]
        result = process_dialogue(dialogues, seed=42)
        assert "<next_action_question>" not in result[0]["text"]
        assert result[1]["text"] == "Move the gripper to the cup."

    def test_no_match_returns_copy(self):
        from x2robot_dataset_v2.utils.multimodal_utils import process_dialogue

        dialogues = [
            {"role": "user", "text": "Hello world"},
            {"role": "assistant", "text": "Hi there"},
        ]
        result = process_dialogue(dialogues, seed=42)
        assert result[0]["text"] == "Hello world"
        assert result[1]["text"] == "Hi there"
        # Should be a deep copy
        assert result is not dialogues
        assert result[0] is not dialogues[0]


# ======================================================================
# process_grounding_points tests
# ======================================================================

class TestProcessGroundingPoints:
    """Test grounding point coordinate scaling."""

    def test_qwen2_5_point_scaling(self):
        from x2robot_dataset_v2.utils.multimodal_utils import process_grounding_points

        text = "<point>[100, 200]</point>"
        result = process_grounding_points(
            text, orig_height=400, orig_width=400,
            resized_height=200, resized_width=200,
            model_type="qwen2_5",
        )
        assert "<point>" in result
        # 100 * (200/400) = 50, 200 * (200/400) = 100
        assert "[50, 100]" in result

    def test_qwen2_normalization(self):
        from x2robot_dataset_v2.utils.multimodal_utils import process_grounding_points

        text = "<point>[200, 400]</point>"
        result = process_grounding_points(
            text, orig_height=800, orig_width=400,
            resized_height=400, resized_width=200,
            model_type="qwen2",
        )
        assert "<point>" in result
        # x: 200/400 * 1000 = 500, y: 400/800 * 1000 = 500
        assert "500" in result

    def test_box_scaling(self):
        from x2robot_dataset_v2.utils.multimodal_utils import process_grounding_points

        text = "<box>[100, 100, 200, 200]</box>"
        result = process_grounding_points(
            text, orig_height=400, orig_width=400,
            resized_height=200, resized_width=200,
            model_type="qwen2_5",
        )
        assert "<box>" in result
        assert "[50, 50, 100, 100]" in result

    def test_no_match_passthrough(self):
        from x2robot_dataset_v2.utils.multimodal_utils import process_grounding_points

        text = "No grounding points here."
        result = process_grounding_points(
            text, 100, 100, 50, 50, "qwen2"
        )
        assert result == text


# ======================================================================
# MixedEpilogueProcessor tests
# ======================================================================

class TestMixedEpilogueProcessor:
    """Test that 'mixed' is registered as an alias for WallxEpilogueProcessor."""

    def test_registry(self):
        from x2robot_dataset_v2.processors.epilogue import EPILOGUE_REGISTRY
        assert "mixed" in EPILOGUE_REGISTRY
        # "mixed" is now an alias for wallx (handles mixed batches natively)
        assert EPILOGUE_REGISTRY["mixed"] is EPILOGUE_REGISTRY["wallx"]


# ======================================================================
# Integration: per-source processor routing in __getitem__
# ======================================================================

class TestPerSourceProcessorRouting:
    """Test that __getitem__ uses per-source processors when available."""

    def test_source_type_tag_in_result(self):
        """Action source should tag result with _source_type."""
        from x2robot_dataset_v2.datasets.x2robot_dataset import X2RobotDataset
        from x2robot_dataset_v2.readers.frame_decoder import X2RobotFrameDecoder

        # Create a minimal action source with real data structure
        episodes = _make_episodes(1, cam_mapping={"cam0": "face_view"})
        src = _make_source("action", episodes)

        # Create minimal dataset (no processors, just routing logic)
        dataset = X2RobotDataset(
            sources=[src],
            decoder=X2RobotFrameDecoder.__new__(X2RobotFrameDecoder),
        )

        # We can't call __getitem__ without real video files,
        # but we can verify the source routing
        source, local_idx = dataset._resolve_source(0)
        assert source.name == "action"
        assert source.source_type == "action"
        assert not source.is_multimodal

    def test_multimodal_source_routing(self):
        """Multimodal source should route to _get_multimodal_item."""
        from x2robot_dataset_v2.datasets.x2robot_dataset import X2RobotDataset
        from x2robot_dataset_v2.readers.frame_decoder import X2RobotFrameDecoder

        # Action source
        action_eps = _make_episodes(2, cam_mapping={"cam0": "face_view"})
        action_src = _make_source("action", action_eps)

        # Multimodal source
        mm_eps = _make_multimodal_episodes(1)
        mm_src = _make_source("mm", mm_eps, source_type="multimodal")

        dataset = X2RobotDataset(
            sources=[action_src, mm_src],
            decoder=X2RobotFrameDecoder.__new__(X2RobotFrameDecoder),
        )

        # Multimodal indices start after action's total_frames
        mm_start = action_src.total_frames
        source, local_idx = dataset._resolve_source(mm_start)
        assert source.name == "mm"
        assert source.is_multimodal
