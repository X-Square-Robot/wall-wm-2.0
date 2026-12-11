from types import SimpleNamespace

from wall_x.trainer.adapters.vap_base_adapter import VAPBaseAdapter


class _Scalar:
    def __init__(self, key):
        self.key = key

    def detach(self):
        return self

    def item(self):
        return 1.0


def test_vap_output_metric_collectives_use_identical_key_order_on_every_rank():
    adapter = SimpleNamespace(
        cfg=SimpleNamespace(model=SimpleNamespace(num_interleave_chunks=2))
    )
    outputs = {
        "video_loss": _Scalar("video_loss"),
        "action_loss": _Scalar("action_loss"),
        "action_xm_best_of_k": _Scalar("action_xm_best_of_k"),
        "action_soar_active": _Scalar("action_soar_active"),
        "ar_stage_a0_loss": _Scalar("ar_stage_a0_loss"),
        "ar_stage_v1_fraction": _Scalar("ar_stage_v1_fraction"),
    }
    collective_order = []

    def reduce_scalar(value):
        collective_order.append(value.key)
        return value

    VAPBaseAdapter.collect_output_stats(
        adapter,
        outputs,
        step_stats={},
        reduce_tensor_fn=reduce_scalar,
        true_gather_fn=None,
    )

    assert collective_order == sorted(outputs)
