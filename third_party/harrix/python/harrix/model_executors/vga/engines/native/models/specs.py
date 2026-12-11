"""Supported Wan model specifications."""

from dataclasses import dataclass


@dataclass(frozen=True)
class WanModelSpec:
    name: str
    model_ids: tuple[str, ...]
    dim: int
    in_dim: int
    ffn_dim: int
    out_dim: int
    num_heads: int
    num_layers: int
    vae: str
    conditioning: str
    temporal_compression: int = 4
    separated_timestep: bool = False

    def dit_kwargs(self) -> dict:
        return {
            "dim": self.dim,
            "in_dim": self.in_dim,
            "ffn_dim": self.ffn_dim,
            "out_dim": self.out_dim,
            "text_dim": 4096,
            "freq_dim": 256,
            "eps": 1e-6,
            "patch_size": (1, 2, 2),
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "seperated_timestep": self.separated_timestep,
            "require_clip_embedding": False,
            "require_vae_embedding": False,
            "fuse_vae_embedding_in_latents": self.conditioning == "fused",
        }


WAN_MODEL_SPECS = (
    WanModelSpec(
        name="wan2.1-t2v-1.3b",
        model_ids=("Wan-AI/Wan2.1-T2V-1.3B",),
        dim=1536,
        in_dim=16,
        ffn_dim=8960,
        out_dim=16,
        num_heads=12,
        num_layers=30,
        vae="2.1",
        conditioning="none",
    ),
    WanModelSpec(
        name="wan2.2-ti2v-5b",
        model_ids=("Wan-AI/Wan2.2-TI2V-5B",),
        dim=3072,
        in_dim=48,
        ffn_dim=14336,
        out_dim=48,
        num_heads=24,
        num_layers=30,
        vae="2.2",
        conditioning="fused",
        separated_timestep=True,
    ),
)


def resolve_wan_model_spec(model_configs) -> WanModelSpec:
    model_ids = {
        config.model_id for config in model_configs if config.model_id is not None
    }
    matches = [
        spec
        for spec in WAN_MODEL_SPECS
        if any(model_id in model_ids for model_id in spec.model_ids)
    ]
    if len(matches) != 1:
        supported = ", ".join(spec.name for spec in WAN_MODEL_SPECS)
        raise ValueError(
            f"expected one supported Wan base model ({supported}), got {sorted(model_ids)}"
        )
    return matches[0]
