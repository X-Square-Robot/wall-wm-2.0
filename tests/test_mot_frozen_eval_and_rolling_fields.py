"""Frozen pipeline children stay in eval under ``model.train()``; rolling
recipes must state the fields whose code default is the pre-rolling behaviour;
the training recipe declares its rolling-context contract."""

from __future__ import annotations

import glob
import os

import pytest
import torch
import yaml

from wall_x.model.vga.modeling.base import BasePipeline
from wall_x.model.vga.mot_mode import (
    ROLLING_EXPLICIT_FIELDS,
    missing_explicit_rolling_fields,
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOT = os.path.join(REPO, "configs/models/vga")


class _Pipe(BasePipeline):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.text_encoder = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.1))
        self.dit = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.1))
        self.lora_host = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.1))


def test_frozen_children_stay_in_eval_after_train():
    pipe = _Pipe()
    pipe.freeze_except(["dit"])
    # a LoRA-style trainable parameter inside an otherwise frozen child
    pipe.lora_host[0].weight.requires_grad_(True)
    pipe.train()
    assert not pipe.text_encoder.training and not pipe.text_encoder[1].training
    assert pipe.dit.training and pipe.dit[1].training
    assert pipe.lora_host.training  # has a trainable parameter: follows mode
    x = torch.ones(2, 4)
    assert torch.equal(pipe.text_encoder(x), pipe.text_encoder(x))  # no dropout
    pipe.eval()
    assert not pipe.dit.training
    pipe.train()
    assert pipe.dit.training and not pipe.text_encoder.training


def test_rolling_fields_are_required_only_for_rolling_recipes():
    assert missing_explicit_rolling_fields({"mot_enabled": True}) == []
    full = {"mot_enabled": True, "mot_rolling_context": True}
    full.update({k: None for k in ROLLING_EXPLICIT_FIELDS})
    assert missing_explicit_rolling_fields(full) == []
    assert missing_explicit_rolling_fields({**full, "mot_proprio_dim": 20}) == [
        "mot_proprio_route"
    ]
    partial = dict(full)
    del partial["mot_action_rope"]
    assert missing_explicit_rolling_fields(partial) == ["mot_action_rope"]


@pytest.mark.parametrize("path", [os.path.join(MOT, "optimized_infra.yaml")])
def test_every_recipe_states_its_rolling_fields(path):
    model = (yaml.safe_load(open(path)) or {}).get("model")
    assert missing_explicit_rolling_fields(model) == [], os.path.basename(path)
