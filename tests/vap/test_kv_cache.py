import torch

from wall_x.model.vap.runtime.kv_cache import VAPAttentionKVCache


def test_active_kv_tail_reuses_one_buffer_without_mutating_prefix():
    prefix_key = torch.randn(1, 2, 5, 4)
    prefix_value = torch.randn(1, 2, 5, 4)
    cache = VAPAttentionKVCache(
        key=prefix_key,
        value=prefix_value,
        active_capacity=3,
    )
    saved_key = cache.key.clone()
    saved_value = cache.value.clone()

    first_key = torch.randn(1, 2, 3, 4)
    first_value = torch.randn(1, 2, 3, 4)
    combined_key, combined_value = cache.update_active(first_key, first_value)
    key_pointer = combined_key.data_ptr()
    value_pointer = combined_value.data_ptr()
    assert combined_key.shape[-2] == 8
    assert torch.equal(combined_key[..., :5, :], saved_key)
    assert torch.equal(combined_value[..., :5, :], saved_value)
    assert torch.equal(combined_key[..., 5:, :], first_key)
    assert torch.equal(combined_value[..., 5:, :], first_value)

    second_key = torch.randn_like(first_key)
    second_value = torch.randn_like(first_value)
    updated_key, updated_value = cache.update_active(second_key, second_value)
    assert updated_key.data_ptr() == key_pointer
    assert updated_value.data_ptr() == value_pointer
    assert torch.equal(cache.key, saved_key)
    assert torch.equal(cache.value, saved_value)
    assert torch.equal(updated_key[..., 5:, :], second_key)
    assert torch.equal(updated_value[..., 5:, :], second_value)
