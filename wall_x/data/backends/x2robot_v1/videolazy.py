import numpy as np
from tqdm import tqdm
import yaml


from x2robot_dataset.configs.config import X2RDataConfig
from x2robot_dataset.processors.wallx_processor import WallxDataProcessor


class VideoLazyDataset:
    def __init__(self, model_config, dataset_items=None, keys=[], episode_index=None):

        data_config = X2RDataConfig.from_yaml_dict(model_config)

        self.dataset_processor = WallxDataProcessor(
            config=data_config,
        )
        # assert len(keys) > 0, "At least one key must be specified for the dataset."

        self.data = {key: [] for key in keys}
        for cnt, topic_item in tqdm(
            enumerate(dataset_items), total=len(dataset_items), desc="Loading dataset"
        ):
            episodes_list = self.dataset_processor._default_check_episode_fn(topic_item)
            if episode_index is not None:
                episodes_list = [episodes_list[episode_index]]
            for i in range(len(episodes_list)):
                frames = self.dataset_processor.get_image_and_instruction_lazy_frame(
                    episodes_list[i], step=data_config.action_horizon_ar
                )
                if len(keys) == 0:
                    keys = list(frames[0].keys())
                for key in keys:
                    self.data[key] += [frame[key] for frame in frames if key in frame]
                if i == 5:
                    break

            path = topic_item["path"].replace("/", "_").replace(":", "_")
            print(
                f"VideoLazyDataset: {len(self.data[keys[0]])} frames loaded from {path}"
            )
        for key in self.data:
            self.data[key] = np.array(self.data[key])
            print(f"VideoLazyDataset: {key} shape: {self.data[key].shape}")


def init_dataset(args) -> VideoLazyDataset:
    with open(args.config_path, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    return VideoLazyDataset(config)
