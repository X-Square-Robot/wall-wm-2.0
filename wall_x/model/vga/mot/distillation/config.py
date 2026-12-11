"""Video-only rCM recipe; defaults match the original 5B implementation."""
from dataclasses import dataclass, field, fields
import math

from wall_x.config.hyperparams_config import AdamWConfig, ConstantSchedulerConfig, TrainHyperParams


@dataclass(frozen=True)
class RCMConfig:
    student_lr: float = 2e-6
    fake_lr: float = 4e-7
    weight_decay: float = 0.01
    scm_weight: float = 1.0
    dmd_weight: float = 1.0
    tangent_warmup: int = 1000  # student updates, not dataloader iterations
    fake_updates: int = 5
    sigma_max: float = 80.0
    time_scale: float = 1000.0
    intermediate_angles: tuple = (1.5, 1.4, 1.0)
    log_sigma_mean: float = 0.7
    log_sigma_std: float = 1.6
    discriminator_shift: float = 5.0

    def __post_init__(self):
        if self.fake_updates < 1 or self.tangent_warmup < 0:
            raise ValueError("fake_updates must be positive and tangent_warmup nonnegative")
        angles = (math.atan(self.sigma_max), *self.intermediate_angles, 0.0)
        if len(angles) != 5 or not all(a > b for a, b in zip(angles, angles[1:])):
            raise ValueError("four-step sampling requires three decreasing intermediate angles")
        for name in ("student_lr", "fake_lr", "sigma_max", "time_scale", "log_sigma_std", "discriminator_shift"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")



@dataclass
class RCMHyperParams(TrainHyperParams):
    algorithm: str = "rcm"
    teacher_checkpoint: str = ""
    pretrained: str = ""
    prepared_batches: str = ""
    rcm: RCMConfig = field(default_factory=RCMConfig)
    optimizer: AdamWConfig = field(default_factory=lambda: AdamWConfig(
        betas=(0.0, 0.999), weight_decay=0.01, fused=False, foreach=False,
        enable_grad_clip=False,
    ))
    scheduler: ConstantSchedulerConfig = field(default_factory=ConstantSchedulerConfig)


def validate_hyperparams(raw):
    for cls, values in ((RCMHyperParams, raw), (RCMConfig, raw.get("rcm", {}))):
        if not isinstance(values, dict):
            raise TypeError(f"{cls.__name__} must be a mapping")
        unknown = values.keys() - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown {cls.__name__} fields: {sorted(unknown)}")


def validate_training_config(cfg):
    hp, ddp = cfg.hyperparams, cfg.distributed
    if ddp.backend != "ddp" or ddp.sp_size != 1:
        raise ValueError("VGA rCM currently supports DDP without sequence parallelism")
    if ddp.use_amp and not ddp.bf16:
        raise ValueError("VGA rCM keeps FP32 master parameters with BF16 autocast")
    if hp.gradient_accumulation_steps != 1 or hp.batch_size_per_gpu != 1:
        raise ValueError("First VGA rCM recipe requires one fresh window per stage/rank")
    if hp.ema_decay is not None or cfg.debug.torch_compile:
        raise ValueError("VGA rCM does not support EMA or compiled JVP")
    if not hp.teacher_checkpoint:
        raise ValueError("hyperparams.teacher_checkpoint is required for VGA rCM")
    opt = hp.optimizer
    if (opt.optimizer_type != "adamw" or tuple(opt.betas) != (0.0, 0.999)
            or opt.fused or opt.foreach or opt.enable_grad_clip or opt.eps != 1e-8):
        raise ValueError("VGA rCM retains AdamW betas=(0,.999), eps=1e-8, no fusion/clipping")
    if hp.scheduler.scheduler_type != "constant" or hp.scheduler.num_warmup_steps:
        raise ValueError("VGA rCM retains constant learning rates")
    if cfg.logging.enable_validation:
        raise ValueError("Use internal evaluation separately; disable logging.enable_validation")


def teacher_config(checkpoint):
    from pathlib import Path
    import yaml

    with (Path(checkpoint) / "config.yml").open() as stream:
        raw = yaml.load(stream, Loader=yaml.FullLoader)
    model = raw["model"]
    if not (model.get("mot_enabled") and model.get("mot_rolling_context")
            and not model.get("mot_context_actions") and not model.get("mot_text_tower_enabled")
            and model.get("mot_mosaic_layout") == "top_320x384"
            and model.get("mot_video_attention_mask_mode") == "first_frame_causal"
            and any("Wan2.2-TI2V-5B" in p for p in model["model_id_with_origin_paths"])):
        raise ValueError("rCM requires the 110k 5B, vision-only rolling-history contract")
    return raw
