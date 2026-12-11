"""RTC random prefix-column dropout producer —— dataset_v2 epilogue 侧验收。

producer = WallxEpilogueProcessor._sample_rtc_random_prefix_drop（staticmethod，
纯函数）：每 flow block 独立，前 max(D_b-keep_last_k,0) 帧可 drop、各以 drop_prob i.i.d.，
末 keep_last_k 帧永不 drop，suffix 帧永不 drop。num_flow_samples=1 退化 baseline。

    pytest tests/processors/test_rtc_random_prefix_drop.py -v   # GPU-free
"""

from __future__ import annotations

import torch

from x2robot_dataset_v2.processors.epilogue.wallx_epilogue import WallxEpilogueProcessor

_drop = WallxEpilogueProcessor._sample_rtc_random_prefix_drop


def test_shape_and_dtype():
    pin = torch.zeros(2, 3 * 8, dtype=torch.bool)
    out = _drop(pin, num_flow_samples=3, drop_prob=0.5, keep_last_k=2)
    assert out.shape == (2, 24) and out.dtype == torch.bool


def test_drop_prob_zero_drops_nothing():
    pin = torch.zeros(1, 8, dtype=torch.bool)
    pin[0, :5] = True
    assert not bool(_drop(pin, 1, 0.0, 2).any())


def test_keep_last_k_full_drop_per_block():
    T, k = 8, 2
    pin = torch.zeros(1, k * T, dtype=torch.bool)
    pin[0, 0:5] = True  # block0 d_b=5
    pin[0, T : T + 3] = True  # block1 d_b=3
    out = _drop(pin, k, 1.0, 2).reshape(k, T).int().tolist()
    assert out[0] == [1, 1, 1, 0, 0, 0, 0, 0]  # eligible {0,1,2}, kept {3,4}
    assert out[1] == [1, 0, 0, 0, 0, 0, 0, 0]  # eligible {0}, kept {1,2}


def test_suffix_and_kept_never_dropped():
    pin = torch.zeros(1, 8, dtype=torch.bool)
    pin[0, :4] = True
    assert _drop(pin, 1, 1.0, 2).reshape(8).int().tolist() == [1, 1, 0, 0, 0, 0, 0, 0]


def test_keep_last_k_ge_d_b_drops_nothing():
    pin = torch.zeros(1, 8, dtype=torch.bool)
    pin[0, :2] = True  # d_b=2 <= keep_last_k
    assert not bool(_drop(pin, 1, 1.0, 2).any())


def test_drop_in_range_only_marks_eligible():
    torch.manual_seed(0)
    T, k = 10, 4
    pin = torch.zeros(1, k * T, dtype=torch.bool)
    d_bs = [7, 5, 3, 9]
    for i, d in enumerate(d_bs):
        pin[0, i * T : i * T + d] = True
    out = _drop(pin, k, 0.5, 2).reshape(k, T)
    for i, d in enumerate(d_bs):
        assert not bool(out[i, max(d - 2, 0) :].any()), f"block {i} dropped 越界"
