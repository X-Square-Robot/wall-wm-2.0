"""chunk_relative_targets.proprio_drop_domains: listed domains emit no chunk-start proprio."""
import inspect

from x2robot_dataset_v2.processors.action import chunk_relative_ee20_action_processor as m


def test_option_is_parsed_and_applied_only_to_the_emitted_proprio():
    src = inspect.getsource(m)
    assert 'targets.get("proprio_drop_domains")' in src
    body = src[src.index("proprio_mask = start_mask"):src.index("return result", src.index("proprio_mask = start_mask"))]
    assert "torch.zeros_like(start_mask)" in body
    assert "MOT_PROPRIO_CHUNK_START_MASK_KEY] = proprio_mask" in body
    # the targets keep using start_mask (computed earlier), never proprio_mask
    assert "target_mask" not in body
