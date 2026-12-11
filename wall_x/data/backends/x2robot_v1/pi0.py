"""PI0 dataset loader that bypasses Qwen-specific preprocessing."""

import copy
import torch
from x2robot_dataset.datasets.vla_dynamic_robot_dataset import VLADynamicRobotDataset


class PaliGemmaImageProcessorAdapter:
    """Adapter for PaliGemma image processor to add image_grid_thw field."""

    def __init__(self, image_processor):
        self._image_processor = image_processor
        # Copy all attributes from original processor
        for attr in dir(image_processor):
            if not attr.startswith("_") and attr not in ["__call__"]:
                try:
                    setattr(self, attr, getattr(image_processor, attr))
                except Exception:
                    pass

        # PaliGemma doesn't have merge_size, but wallx code expects it
        # Set a default value (Qwen typically uses 14, but PaliGemma doesn't use this)
        if not hasattr(self, "merge_size"):
            self.merge_size = 14  # Default value for compatibility

    def __call__(self, images=None, videos=None, return_tensors="pt", **kwargs):
        """Call the underlying image processor and add image_grid_thw."""
        # PaliGemma doesn't support videos parameter, only pass it if not None
        call_kwargs = {"return_tensors": return_tensors, **kwargs}
        if images is not None:
            call_kwargs["images"] = images
        # Don't pass videos=None to avoid warnings from PaliGemma processor
        # Only pass videos if it's actually provided (not None)
        if videos is not None:
            call_kwargs["videos"] = videos

        result = self._image_processor(**call_kwargs)

        # Add image_grid_thw if images were processed
        if images is not None and "pixel_values" in result:
            pixel_values = result["pixel_values"]
            batch_size = pixel_values.shape[0]

            # Create image_grid_thw: format is flattened list of tensors/arrays
            # Each element corresponds to one image placeholder in the text
            # Qwen format: flattened list, each element is a tensor [T, H, W] or [num_images, 3]
            # For PaliGemma, we assume single image per sample, 224x224
            # The list should be flattened: one element per image placeholder
            image_grid_thw = []
            for _ in range(batch_size):
                # Each image: [1, 224, 224] - single frame, 224x224 resolution
                # Convert to tensor/array that supports .prod()
                # Format: [3] tensor with values [T, H, W] = [1, 224, 224]
                grid = torch.tensor([1, 224, 224], dtype=torch.long)
                image_grid_thw.append(grid)

            result["image_grid_thw"] = image_grid_thw

        # Add video_grid_thw if videos were processed (for compatibility)
        if videos is not None and "pixel_values_videos" in result:
            pixel_values_videos = result["pixel_values_videos"]
            batch_size = pixel_values_videos.shape[0]
            video_grid_thw = []
            for _ in range(batch_size):
                # Convert to tensor/array that supports .prod()
                # Format: [3] tensor with values [T, H, W] = [1, 224, 224]
                grid = torch.tensor([1, 224, 224], dtype=torch.long)
                video_grid_thw.append(grid)
            result["video_grid_thw"] = video_grid_thw

        return result


class PaliGemmaProcessorAdapter:
    """Adapter to make PaliGemma processor compatible with WallxDataProcessor.

    This adapter wraps the PaliGemma processor and adds image_grid_thw field
    that WallxDataProcessor expects, even though PaliGemma doesn't provide it.
    """

    def __init__(self, processor):
        self.processor = processor
        # Wrap image_processor to add image_grid_thw
        self.image_processor = PaliGemmaImageProcessorAdapter(processor.image_processor)
        self.tokenizer = processor.tokenizer
        # Replace the processor's image_processor with the adapted one
        # This ensures that when processor.__call__ is invoked, it uses the adapted image_processor
        self.processor.image_processor = self.image_processor

    def __call__(self, *args, **kwargs):
        """Call the underlying processor."""
        return self.processor(*args, **kwargs)


def load_pi0_dataset(
    data_config,
    processor,  # PaliGemma processor
    normalizer_action,
    normalizer_propri,
    primary_pool_start_index,
    secondary_pool_start_index,
    rank,
    world_size,
    resume_batches=0,
):
    """Load dataset for PI0 model with PaliGemma processor adapter."""
    from x2robot_dataset.processors.pi_processor import PiDataProcessor

    # Wrap processor with adapter to add image_grid_thw
    adapted_processor = PaliGemmaProcessorAdapter(processor)
    adapted_val_processor = PaliGemmaProcessorAdapter(copy.deepcopy(processor))

    # Create WallxDataProcessor with adapted processors
    processor_wrapper = PiDataProcessor(
        train_processor=adapted_processor,
        val_processor=adapted_val_processor,
        train_action_tokenizer=None,  # PI0 doesn't use action tokenizer
        val_action_tokenizer=None,
        normalizer_action=normalizer_action,
        normalizer_propri=normalizer_propri,
        config=data_config,
    )

    dataset = VLADynamicRobotDataset(
        data_config=data_config,
        processor=processor_wrapper,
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
        print("PI0 Data Loading Configuration:")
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

    return dataset
