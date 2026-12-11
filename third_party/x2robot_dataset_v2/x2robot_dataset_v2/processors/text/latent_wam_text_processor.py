"""LatentWamTextProcessor -- extends WallxTextProcessor for Being-H0.7."""

from typing import Any, Dict, List, Optional

import random

from x2robot_dataset_v2.processors.text.base import register_text_processor
from x2robot_dataset_v2.processors.text.wallx_text_processor import (
    WallxTextProcessor,
)


@register_text_processor("wallx_latent_wam")
class LatentWamTextProcessor(WallxTextProcessor):
    """Wall-x text processor with Being-H0.7 latent query placeholders.

    Adds ``latent_query_k`` ``<|latent_query|>`` tokens immediately before
    the ``<|action|>`` block in the postfix.  When ``latent_query_k == 0``
    the output is byte-identical to :class:`WallxTextProcessor`.
    """

    LATENT_QUERY = "<|latent_query|>"

    def __init__(self, latent_query_k: int = 16, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.latent_query_k = latent_query_k

    def _build_action_prompt(
        self,
        frame_info: Dict[str, Any],
        info: Dict[str, Any],
        dataset_name: str,
        cam_mapping: Dict[str, str],
        robot_id: str,
        uid: str,
        user_request: str,
        is_train: bool,
        rng: random.Random,
        robot_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        result = super()._build_action_prompt(
            frame_info, info, dataset_name, cam_mapping,
            robot_id, uid, user_request, is_train, rng,
            robot_type=robot_type,
        )
        if self.latent_query_k > 0:
            latent_prefix = self.LATENT_QUERY * self.latent_query_k
            result["postfix_text"] = latent_prefix + result["postfix_text"]
        return result


__all__ = ["LatentWamTextProcessor"]
