import json
import os
import torch
import yaml
import zlib
import random
import warnings
from typing import List, Dict, Any, Optional

from x2robot_utils.constants.registry import default_dataset_type
from x2robot_dataset.configs.config import X2RDataConfig
from x2robot_dataset.processors.wallx_processor import WallxDataProcessor
from x2robot_dataset.processors.vg_processor import VGDataProcessor


def deterministic_topic_seed(path: str, seed: int) -> int:
    return (zlib.adler32(path.encode("utf-8")) ^ int(seed)) & 0xFFFFFFFF


class OpenLoopDataset(torch.utils.data.Dataset):
    """Wall-X openloop dataset backed by ``WallxDataProcessor``."""

    def __init__(
        self,
        topic_path,
        train_config: Dict[str, Any],
        model_config: Dict[str, Any],
        episode_type=None,
        cam_mapping=None,
        processor: Optional[WallxDataProcessor] = None,
        tokenizer_mixin=None,
        normalizer_action=None,
        normalizer_propri=None,
        is_train=True,
        disable_shuffle=False,
    ) -> None:
        self.topic_path = topic_path

        # Auto-detect episode_type from report.json if not explicitly provided
        if episode_type is None:
            fallback = default_dataset_type()
            report_path = os.path.join(topic_path, "report.json")
            if os.path.isfile(report_path):
                try:
                    with open(report_path, "r") as f:
                        report = json.load(f)
                    episode_type = report.get("dataset_type", fallback)
                except (json.JSONDecodeError, OSError):
                    episode_type = fallback
            else:
                episode_type = fallback
            if episode_type is None and fallback is None:
                raise ValueError(
                    "report.json has no dataset_type and no default is "
                    "configured; set "
                    "X2ROBOT_DOMAIN_REGISTRY_PATH.default_dataset_type"
                )

        data_config = X2RDataConfig.from_yaml_dict(train_config)

        self.dataset_processor = WallxDataProcessor(
            train_processor=processor,
            val_processor=processor,
            tokenizer_mixin=tokenizer_mixin,
            normalizer_action=normalizer_action,
            normalizer_propri=normalizer_propri,
            config=data_config,
            noise_scheduler=getattr(model_config, "noise_scheduler", {}),
        )

        topic_item = {
            "path": topic_path,
            "type": episode_type,
        }
        if cam_mapping is not None:
            topic_item["cam_mapping"] = cam_mapping

        # Use the unified episode checker so report.json dataset_type maps to
        # the canonical normalizer key.
        try:
            episodes_list = self.dataset_processor.check_episode(topic_item)
        except AttributeError:
            # Backward compatibility with older processor versions.
            warnings.warn(
                "OpenLoopDataset fallback to _default_check_episode_fn is deprecated and will be removed in a future release.",
                DeprecationWarning,
                stacklevel=2,
            )
            episodes_list = self.dataset_processor._default_check_episode_fn(topic_item)
        self.rng = random.Random(
            deterministic_topic_seed(topic_item["path"], seed=data_config["seed"])
            # deterministic_topic_seed(topic_item["path"], seed=10234)  # FIXME
        )
        if disable_shuffle:
            # 禁用shuffle和划分，直接使用全部episodes
            self.episodes_list = episodes_list
            print(
                f"OpenLoopDataset: {len(self.episodes_list)} episodes loaded from {topic_path} (shuffle disabled)"
            )
        else:
            episodes_list = episodes_list[:]
            self.rng.shuffle(episodes_list)

            # 按frames总量做贪心切分，目标是逼近 train_test_split
            total_frames = sum(e["num_frames"] for e in episodes_list)
            target_train = int(total_frames * float(data_config.train_test_split))

            train_list, val_list = [], []
            acc_train = 0
            for ep in episodes_list:
                # 若加入后仍不超过目标，或 val 还没 ep，则先放train
                if acc_train + ep["num_frames"] <= target_train:
                    train_list.append(ep)
                    acc_train += ep["num_frames"]
                else:
                    val_list.append(ep)

            if is_train:
                self.episodes_list = train_list
            else:
                self.episodes_list = val_list
            train_split = "train" if is_train else "val"
            print(
                f"OpenLoopDataset: {len(self.episodes_list)} episodes loaded from {topic_path}, split: {train_split}"
            )
        if not self.episodes_list:
            raise ValueError(
                f"No episodes found at {topic_path}. Please verify the path."
            )

        self.processor = processor
        self.tokenizer_mixin = tokenizer_mixin
        self.normalizer_action = normalizer_action
        self.normalizer_propri = normalizer_propri

    def load_episode(self, episode_index: int):
        if episode_index >= len(self.episodes_list):
            raise IndexError(
                f"episode_index {episode_index} is out of range for {len(self.episodes_list)} episodes."
            )

        episode = self.episodes_list[episode_index]
        self.frames = self.dataset_processor._get_normal_frame(
            episode, is_train=False, rng=self.rng
        )

        # 打印 episode 完整路径
        episode_path = episode.get("path", episode.get("episode_path", "unknown"))
        print(
            f"OpenLoopDataset: {len(self.frames)} frames loaded from {self.topic_path} "
            f"for episode index {episode_index}"
        )
        print(f"Episode full path: {episode_path}")

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, idx: int):
        batch = [self.frames[idx]]
        batched = self.dataset_processor._collate_nested_dicts(batch)
        try:
            # 兼容新版本 x2robot_dataset：
            # `_process_batch` 参数名由 `action_tokenizer` 改为 `tokenizer_mixin`。
            batched = self.dataset_processor._process_batch(
                batched,
                self.processor,
                tokenizer_mixin=self.tokenizer_mixin,
                is_train=False,
                rng=self.rng,
            )
        except TypeError:
            # 兼容旧版本 x2robot_dataset：
            # 若新参数名不被接受（抛 TypeError），回退到旧参数名调用。
            warnings.warn(
                "OpenLoopDataset fallback to action_tokenizer arg is deprecated and will be removed in a future release.",
                DeprecationWarning,
                stacklevel=2,
            )
            batched = self.dataset_processor._process_batch(
                batched,
                self.processor,
                action_tokenizer=self.tokenizer_mixin,
                is_train=False,
                rng=self.rng,
            )
        return batched


class VGOpenLoopDataset(torch.utils.data.Dataset):
    """VG openloop dataset leveraging ``VGDataProcessor`` for frame processing."""

    def __init__(
        self,
        args,
        model_config: Dict[str, Any],
        processor: Optional[VGDataProcessor] = None,
        tokenizer_mixin=None,
        normalizer_action=None,
        normalizer_propri=None,
    ) -> None:
        data_config = X2RDataConfig.from_yaml_dict(model_config)

        if processor is None:
            processor = VGDataProcessor(
                config=data_config,
                normalizer_action=normalizer_action,
                normalizer_propri=normalizer_propri,
            )
        else:
            assert isinstance(
                processor, VGDataProcessor
            ), "processor must be an instance of VGDataProcessor"
            assert isinstance(
                processor, VGDataProcessor
            ), "processor must be an instance of VGDataProcessor"
            processor.normalizer_action = normalizer_action
            processor.normalizer_propri = normalizer_propri

        topic_item: Dict[str, Any] = {"path": args.episodes_path}
        episodes_list = processor.check_episode(topic_item)
        if not episodes_list:
            raise ValueError(
                f"No VG episodes found at {args.episodes_path}. Please verify the path or cache."
            )

        episode_index = getattr(args, "episode_index", 0) or 0
        if episode_index >= len(episodes_list):
            raise IndexError(
                f"episode_index {episode_index} is out of range for {len(episodes_list)} episodes."
            )

        episode = episodes_list[episode_index]
        frames: List[Dict[str, Any]] = []
        frame_generator = processor.get_frame(episode)
        for chunk in frame_generator:
            frames.extend(chunk)

        if not frames:
            raise ValueError(
                f"VGOpenLoopDataset: No frames decoded from episode index {episode_index} at {args.episodes_path}."
            )

        print(
            f"VGOpenLoopDataset: {len(frames)} frames loaded from {args.episodes_path} "
            f"for episode index {episode_index}"
        )

        self.frames = frames
        self.processor = processor
        self.tokenizer_mixin = tokenizer_mixin

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, idx: int):
        batch = [self.frames[idx]]
        batched = self.processor._collate_nested_dicts(batch)
        if hasattr(self.processor, "_uwm_process_batch"):
            batched = self.processor._uwm_process_batch(batched)
        return batched


def init_dataset(
    args,
    processor=None,
    tokenizer_mixin=None,
    normalizer_action=None,
    normalizer_propri=None,
) -> OpenLoopDataset:
    with open(args.config_path, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    return OpenLoopDataset(
        topic_path=args.episodes_path,
        train_config=config,
        model_config=None,
        processor=processor,
        tokenizer_mixin=tokenizer_mixin,
        normalizer_action=normalizer_action,
        normalizer_propri=normalizer_propri,
    )


def init_vg_dataset(
    args,
    processor=None,
    tokenizer_mixin=None,
    normalizer_action=None,
    normalizer_propri=None,
) -> VGOpenLoopDataset:
    with open(args.config_path, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    return VGOpenLoopDataset(
        args,
        config,
        processor=processor,
        tokenizer_mixin=tokenizer_mixin,
        normalizer_action=normalizer_action,
        normalizer_propri=normalizer_propri,
    )
