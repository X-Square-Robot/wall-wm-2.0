"""Legacy dispatch for HFTrainer-era v1 call sites.

The old ``HFTrainer`` flow (``qwen_vl_act_trainer`` / ``spirit_trainer`` /
``uwm_trainer`` / ``precompute_text_feature``) reads ``dataset_type``
from the YAML dict, looks up a ``DataConfig`` class, calls its
``from_yaml_dict`` to build the typed config, then looks up a loader
by config class name. The new FSDP trainer goes through
:func:`wall_x.data.build_data` instead; this module exists purely to
keep the legacy flow alive without resurrecting a root-level
``wall_x.data.config``.

``DATASET_CONFIG_CLS_MAP`` still lists all three backends because the
legacy flow is shared with v2/lerobot (their HFTrainer fallback is
via the same ``get_dataset_cls`` mechanism). The three registrations
are wrapped in try/except so a missing closed-source dependency does
not kill the legacy map — requesting an unavailable backend raises
a descriptive error at lookup time.
"""

import logging

logger = logging.getLogger(__name__)

DATASET_CONFIG_CLS_MAP = {}
DATASET_CLS_MAP = {}
_dataset_init_errors = {}


def register_data_config(dataset_name, data_config_cls, dataset_cls):
    DATASET_CONFIG_CLS_MAP[dataset_name] = data_config_cls
    DATASET_CLS_MAP[data_config_cls.__name__] = dataset_cls


# Register Wallx (v1) Dataset — closed-source x2robot_dataset required.
# Register under both names: ``x2robot`` (legacy flat-yaml dataset_type)
# and ``x2robot_v1`` (typed TrainConfig / new backend registry name) so
# legacy HFTrainer paths work regardless of which name the consumer's
# yaml uses.
try:
    from wall_x.data.backends.x2robot_v1.processor import load_wallx_dataset
    from x2robot_dataset.configs.config import X2RDataConfig

    register_data_config("x2robot", X2RDataConfig, load_wallx_dataset)
    register_data_config("x2robot_v1", X2RDataConfig, load_wallx_dataset)
except Exception as e:
    _dataset_init_errors["x2robot"] = e
    _dataset_init_errors["x2robot_v1"] = e


# Register x2robot_v2 Dataset — wraps new build() as a dict-keyed loader.
try:
    from wall_x.data.backends.x2robot_v2.build import load_x2robot_v2

    def _load_x2robot_v2_dataset(data_config, **kwargs):
        config = dict(data_config)
        config.update(kwargs)
        wrapper, _, _ = load_x2robot_v2(config)
        return wrapper

    class _X2RobotV2Config(dict):
        """Thin dict wrapper so v2 flows through the same registry path as v1."""

        @classmethod
        def from_yaml_dict(cls, yaml_dict):
            return cls(yaml_dict)

    register_data_config("x2robot_v2", _X2RobotV2Config, _load_x2robot_v2_dataset)
except Exception as e:
    _dataset_init_errors["x2robot_v2"] = e


# Register Lerobot Dataset.
try:
    from wall_x.data.backends.lerobot.config import LerobotConfig
    from wall_x.data.backends.lerobot.loader import load_lerobot_data

    register_data_config("lerobot", LerobotConfig, load_lerobot_data)
except Exception as e:
    _dataset_init_errors["lerobot"] = e


if len(DATASET_CONFIG_CLS_MAP) == 0:
    error_details = "\n".join(
        f"  {name}: {err}" for name, err in _dataset_init_errors.items()
    )
    raise RuntimeError(f"All dataset backends failed to initialize:\n{error_details}")

if _dataset_init_errors:
    failed = ", ".join(_dataset_init_errors.keys())
    loaded = ", ".join(DATASET_CONFIG_CLS_MAP.keys())
    logger.info(
        "Dataset backends loaded: [%s]. Unavailable (not required unless used): [%s]",
        loaded,
        failed,
    )


def get_dataset_config_cls(dataset_name):
    """Map a YAML ``dataset_type`` string to its ``DataConfig`` class."""
    if dataset_name not in DATASET_CONFIG_CLS_MAP:
        if dataset_name in _dataset_init_errors:
            raise RuntimeError(
                f"Dataset '{dataset_name}' failed to initialize: "
                f"{_dataset_init_errors[dataset_name]}"
            ) from _dataset_init_errors[dataset_name]
        raise KeyError(f"Unknown dataset type: '{dataset_name}'")
    return DATASET_CONFIG_CLS_MAP[dataset_name]


def get_dataset_cls(config):
    """Map a ``DataConfig`` instance to the corresponding legacy loader."""
    cls_name = config.__class__.__name__
    if cls_name in DATASET_CLS_MAP:
        return DATASET_CLS_MAP[cls_name]
    raise ValueError(f"Unsupported dataset config class: {cls_name}")


def load_uwm_data(
    rank=0,
    world_size=1,
    dataload_config=None,
    train_processor=None,
    val_processor=None,
    train_action_tokenizer=None,
    val_action_tokenizer=None,
    accelerator=None,
    batch_size=None,
    dataset_config_path=None,
    normalizer_action=None,
    normalizer_propri=None,
):
    """Legacy VGA loader entry.

    Builds an ``X2RDataConfig`` from a flat yaml dict and hands off to
    :func:`wall_x.data.backends.x2robot_v1.processor.load_vg_dataset`.
    """
    from wall_x.data.backends.x2robot_v1.processor import load_vg_dataset
    from x2robot_dataset.configs.config import X2RDataConfig

    obs_action_keys = list(dataload_config["data"]["agent_pos_config"].keys())
    predict_action_keys = list(dataload_config["data"]["dof_config"].keys())
    logger.info(
        "obs_action_keys: %s, predict_action_keys: %s",
        obs_action_keys,
        predict_action_keys,
    )
    global_batch_size = batch_size * world_size

    data_config = X2RDataConfig.from_yaml_dict(dataload_config)
    train_dataset = load_vg_dataset(
        data_config=data_config,
        rank=rank,
        world_size=world_size,
        normalizer_action=normalizer_action,
        normalizer_propri=normalizer_propri,
    )

    train_num = train_dataset.global_train_iters.value
    train_frames = train_num * batch_size * world_size

    if rank == 0:
        logger.info("\n%s", "=" * 50)
        logger.info("Data Loading Configuration:")
        logger.info("✦ RANK: %s", rank)
        logger.info("✦ WORLD SIZE: %s", world_size)
        logger.info("✦ ORIGINAL BATCH SIZE: %s", global_batch_size)
        logger.info(
            "✦ BATCH SIZE PER DEVICE: %s // %s = %s",
            global_batch_size,
            world_size,
            batch_size,
        )
        logger.info("\nDataset:")
        logger.info("✦ TOTAL FRAMES: %s", train_frames)
        logger.info("✦ TOTAL BATCHES: %s", train_num)
        logger.info("%s\n", "=" * 50)

    return train_dataset, train_num


__all__ = [
    "DATASET_CONFIG_CLS_MAP",
    "DATASET_CLS_MAP",
    "get_dataset_config_cls",
    "get_dataset_cls",
    "register_data_config",
    "load_uwm_data",
]
