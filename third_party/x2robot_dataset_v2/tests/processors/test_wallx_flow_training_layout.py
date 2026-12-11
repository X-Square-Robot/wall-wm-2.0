import torch

from x2robot_dataset_v2.processors.epilogue.wallx_epilogue import (
    WallxEpilogueProcessor,
)


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def convert_tokens_to_ids(self, token):
        return {"<|action|>": 99}.get(token, 1)


def _base_batch():
    # The text stage expands action tokens before tokenization. Action arrays
    # are still per-sample here and are expanded by the flow layout stage.
    return {
        "input_ids": torch.tensor(
            [
                [10, 11, 99, 99, 99, 99, 99, 99, 12, 0],
                [20, 21, 22, 0, 0, 0, 0, 0, 0, 0],
            ],
            dtype=torch.long,
        ),
        "attention_mask": torch.tensor(
            [
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
            ],
            dtype=torch.long,
        ),
        "labels": torch.full((2, 10), -100, dtype=torch.long),
        "dataset_name": ["short", "plain"],
        "_action_sample_indices": [0],
        "action_chunk": torch.arange(6, dtype=torch.float32).reshape(1, 3, 2),
        "dof_mask": torch.ones(1, 3, 2),
        "is_train": True,
    }


def _processor(**extra):
    params = {
        "tokenizer_instance": _Tokenizer(),
        "action_horizon": 3,
        "freq_mapping": {"short": 2},
        **extra,
    }
    return WallxEpilogueProcessor(params=params)


def test_multiflow_layout_repeats_valid_mask_and_pads_non_action_rows():
    proc = _processor(
        num_flow_samples=2,
        flow_time={"enabled": True, "schedule": "uniform"},
    )
    batch = proc._build_wallx_masks(_base_batch())
    batch = proc._apply_flow_training_layout(batch)

    assert batch["input_ids"].shape == (2, 10)
    assert batch["input_ids"][0].tolist() == [10, 11, 99, 99, 99, 99, 99, 99, 12, 0]
    assert batch["attention_mask"][1].tolist() == [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    assert batch["action_chunk"].shape == (1, 6, 2)
    assert batch["dof_mask"].shape == (1, 6, 2)

    positional = batch["positional_masks"]
    assert positional["flow_block_id"][0].tolist() == [-1, -1, 0, 0, 0, 1, 1, 1, -1, -1]
    assert positional["flow_block_id"][1].tolist() == [-1] * 10
    assert positional["valid_flow_action_positions"][0].tolist() == [
        False,
        False,
        True,
        True,
        False,
        True,
        True,
        False,
        False,
        False,
    ]
    assert batch["flow_loss_mask"].tolist() == [[1.0, 1.0, 0.0, 1.0, 1.0, 0.0]]
    assert batch["sample_time"].shape == (1, 6)


def test_rtc_pinned_tokens_remain_valid_but_are_removed_from_flow_loss():
    torch.manual_seed(0)
    proc = _processor(
        num_flow_samples=2,
        flow_time={"enabled": True, "schedule": "uniform"},
        rtc_train={"enabled": True, "prob": 1.0, "max_delay": 1, "rope_gap": 8},
    )
    batch = proc._build_wallx_masks(_base_batch())
    batch = proc._apply_flow_training_layout(batch)

    positional = batch["positional_masks"]
    assert positional["rtc_rope_gap"] == 8
    assert positional["rtc_pinned"][0].tolist() == [
        False,
        False,
        True,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    assert positional["valid_flow_action_positions"][0, 2].item() is True
    assert positional["valid_flow_action_positions"][0, 5].item() is True
    assert batch["flow_loss_mask"].tolist() == [[0.0, 1.0, 0.0, 0.0, 1.0, 0.0]]
    assert batch["sample_time"][0, 0].item() == 1.0
    assert batch["sample_time"][0, 3].item() == 1.0


def test_rtc_can_preserve_first_flow_sample_for_normal_flow_training():
    torch.manual_seed(0)
    proc = _processor(
        num_flow_samples=2,
        flow_time={"enabled": True, "schedule": "uniform"},
        rtc_train={
            "enabled": True,
            "prob": 1.0,
            "max_delay": 1,
            "rope_gap": 8,
            "preserve_first_sample": True,
        },
    )
    batch = proc._build_wallx_masks(_base_batch())
    batch = proc._apply_flow_training_layout(batch)

    positional = batch["positional_masks"]
    assert positional["rtc_pinned"][0].tolist() == [
        False,
        False,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    assert batch["flow_loss_mask"].tolist() == [[1.0, 1.0, 0.0, 0.0, 1.0, 0.0]]
    assert batch["sample_time"][0, 0].item() != 1.0
    assert batch["sample_time"][0, 3].item() == 1.0
