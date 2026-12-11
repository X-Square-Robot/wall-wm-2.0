"""Construct only the requested backend."""
from importlib import import_module

from .config import read_config


def create_pipeline(config, **overrides):
    config = read_config(config, **overrides)
    if not config.weights:
        raise ValueError("weights: supply a checkpoint in the recipe or as an override")
    import torch

    with torch.inference_mode(False), torch.no_grad():
        module = import_module(f".models.{config.model_type}.pipeline", package=__package__)
        return module.Pipeline(config)
