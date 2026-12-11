"""PI0 model adapter — config and weight management for PI0 models."""



class PI0ConfigWeightIO:
    """Adapter for PI0/PI0.5 flow-matching models.

    Handles:
    - Dataclass-based config save/load (not HF PretrainedConfig)
    - Weight loading via load_state_dict(strict=False)
    """

    def save_model_config(self, model_config, path: str):
        """Save PI0 config as YAML (dataclass-based)."""
        import yaml
        from dataclasses import asdict

        with open(path, "w") as f:
            yaml.dump(asdict(model_config), f, default_flow_style=False)

    def load_model_config(self, path: str, **kwargs):
        """Load PI0 config from YAML."""
        import yaml
        from wall_x.model.pi0.pi0_config import PI0Config

        with open(path) as f:
            data = yaml.safe_load(f)
        return PI0Config(**data)

    def load_weights(self, model, path: str, **kwargs):
        """Load PI0 weights."""
        from wall_x.utils.io import load_state_dict

        state_dict = load_state_dict(path)
        model.load_state_dict(state_dict, strict=False)
        return model

# Backward-compatible name; this is a config/weight utility, not a training adapter.
PI0ModelAdapter = PI0ConfigWeightIO
