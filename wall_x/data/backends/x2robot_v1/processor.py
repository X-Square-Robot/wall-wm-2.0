import copy
from x2robot_dataset.processors.wallx_processor import WallxDataProcessor
from x2robot_dataset.datasets.vla_dynamic_robot_dataset import VLADynamicRobotDataset
from x2robot_dataset.processors.vg_processor import VGDataProcessor
from x2robot_dataset.datasets.vg_dynamic_robot_dataset import VGDynamicRobotDataset


class _V1DatasetWrapper:
    """Transparent wrapper adding a PyTorch-conforming ``set_epoch`` to the
    v1 streaming dataset without editing the external x2robot_dataset repo.

    FSDPTrainer invokes ``dataset.set_epoch(epoch)`` every epoch (standard
    PyTorch Sampler contract). v1's ``BaseDynamicRobotDataset`` is a
    streaming pool with no sampler — shuffling lives inside the episode
    container, resume is index-based, and sampling is epoch-agnostic — so
    there is nothing to reseed. The wrapper provides a justified no-op
    and delegates every other attribute to the wrapped dataset via
    ``__getattr__`` (``global_train_iters`` / ``get_train_dataloader`` /
    ``get_val_dataloader`` / ``__len__`` etc. stay untouched).
    """

    def __init__(self, dataset):
        self._dataset = dataset

    def set_epoch(self, epoch: int) -> None:
        del epoch  # epoch-agnostic streaming pool

    def __getattr__(self, name):
        return getattr(self._dataset, name)

    def __len__(self):
        return len(self._dataset)


def load_wallx_dataset(
    data_config,
    model_config,
    processor,
    tokenizer_mixin,
    normalizer_action,
    normalizer_propri,
    primary_pool_start_index,
    secondary_pool_start_index,
    rank,
    world_size,
    resume_batches=0,
):
    processor = WallxDataProcessor(
        train_processor=processor,
        val_processor=copy.deepcopy(processor),
        tokenizer_mixin=tokenizer_mixin,
        normalizer_action=normalizer_action,
        normalizer_propri=normalizer_propri,
        config=data_config,
        noise_scheduler=getattr(model_config, "noise_scheduler", {}),
    )

    dataset = VLADynamicRobotDataset(
        data_config=data_config,
        processor=processor,
        rank=rank,
        world_size=world_size,
        primary_pool_start_index=primary_pool_start_index,
        secondary_pool_start_index=secondary_pool_start_index,
        resume_batches=resume_batches,
    )
    train_num = dataset.global_train_iters.value
    train_frames = train_num * data_config["batch_size"] * world_size
    if rank == 0:
        print("\n" + "=" * 50)
        print("Data Loading Configuration:")
        print(f"✦ RANK: {rank}")
        print(f"✦ WORLD SIZE: {world_size}")
        print(f"✦ ORIGINAL BATCH SIZE: {data_config['batch_size'] * world_size}")
        print(f"✦ BATCH SIZE PER DEVICE: {data_config['batch_size']}")

        print("\nProcessing Configuration:")
        print(f"✦ ACTION HORIZON: {data_config['action_horizon']}")
        print(f"✦ ACTION HISTORY LENGTH: {data_config['action_history_length']}")
        print(f"✦ IMAGE HORIZON: {data_config['image_horizon']}")
        print(f"✦ IMAGE HISTORY LENGTH: {data_config['image_history_length']}")
        print(f"✦ LEFT PADDING: {data_config['left_padding']}")
        print(f"✦ RIGHT PADDING: {data_config['right_padding']}")

        print("\nDataset:")
        print(f"✦ TOTAL FRAMES: {train_frames}")
        print(f"✦ TOTAL BATCHES: {train_num}")
        print("=" * 50 + "\n")
    return _V1DatasetWrapper(dataset)


def load_vg_dataset(
    data_config,
    rank,
    world_size,
    normalizer_action,
    normalizer_propri,
):
    processor = VGDataProcessor(
        normalizer_action=normalizer_action,
        normalizer_propri=normalizer_propri,
        config=data_config,
    )
    dataset = VGDynamicRobotDataset(
        data_config=data_config,
        processor=processor,
        rank=rank,
        world_size=world_size,
    )
    batch_size = data_config["batch_size"]
    global_batch_size = batch_size * world_size
    train_num = dataset.global_train_iters.value
    train_frames = train_num * batch_size * world_size

    if rank == 0:
        print("\n" + "=" * 50)
        print("Data Loading Configuration:")
        print(f"✦ RANK: {rank}")
        print(f"✦ WORLD SIZE: {world_size}")
        print(f"✦ ORIGINAL BATCH SIZE: {global_batch_size}")
        print(
            f"✦ BATCH SIZE PER DEVICE: {global_batch_size} // {world_size} = {batch_size}"
        )

        print("\nProcessing Configuration:")
        print(f"✦ ACTION HORIZON: {data_config['action_horizon']}")
        print(f"✦ ACTION HISTORY LENGTH: {data_config['action_history_length']}")
        print(f"✦ IMAGE HORIZON: {data_config['image_horizon']}")
        print(f"✦ IMAGE HISTORY LENGTH: {data_config['image_history_length']}")
        print(f"✦ LEFT PADDING: {data_config['left_padding']}")
        print(f"✦ RIGHT PADDING: {data_config['right_padding']}")

        print("\nDataset:")
        print(f"✦ TOTAL FRAMES: {train_frames}")
        print(f"✦ TOTAL BATCHES: {train_num}")
        print("=" * 50 + "\n")

    return _V1DatasetWrapper(dataset)
