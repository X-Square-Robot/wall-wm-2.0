"""Spirit VLA model adapter — config and weight management."""



class SpiritConfigWeightIO:
    """Adapter for Spirit VLA models.

    Handles:
    - Mixed config: dataclass (main) + PretrainedConfig (BaseDiT)
    - Weight loading via from_pretrained + load_state_dict
    """

    def save_model_config(self, model_config, path: str):
        """Save Spirit config."""
        import yaml
        from dataclasses import asdict

        with open(path, "w") as f:
            yaml.dump(asdict(model_config), f, default_flow_style=False)

    def load_model_config(self, path: str, **kwargs):
        """Load Spirit config."""
        import yaml

        with open(path) as f:
            return yaml.safe_load(f)

    def load_weights(self, model, path: str, **kwargs):
        """Load Spirit weights."""
        from wall_x.utils.io import load_state_dict

        state_dict = load_state_dict(path)
        model.load_state_dict(state_dict, strict=False)
        return model

# Backward-compatible name; this is a config/weight utility, not a training adapter.
SpiritModelAdapter = SpiritConfigWeightIO
