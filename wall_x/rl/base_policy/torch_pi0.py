"""TorchPi0Extractor — torch backend for BasePolicyExtractor.

Wraps PI0Adapter + a frozen PI0Pytorch model. Behaviour is identical to the
previous inline paths:

  - ``rlt_encdec``: ``PI0Adapter.create_model`` → ``load_weights`` → freeze
  - ``rlt_td3``:    same, then if ``cfg.model.pi0_checkpoint_path`` is set,
                    additionally ``load_frozen_state_dict`` + ``load_state_dict(strict=False)``

If both paths point at the same weights the double-load is harmless under
``strict=False``.
"""

from typing import Dict, Optional

import torch

from wall_x.trainer.adapters.pi0_model_adapter import PI0Adapter
from wall_x.rl.adapters._pi0_view import make_pi0_subcfg_view
from wall_x.rl.base_policy.extractor import BasePolicyExtractor
from wall_x.rl.checkpoint_utils import load_frozen_state_dict


class TorchPi0Extractor(BasePolicyExtractor):
    """Wraps PI0Adapter + a frozen PI0Pytorch.

    Behaviour-identical to the previous inline path (rlt_encdec.create_model /
    rlt_td3 frozen ModuleSpec 'pi0').

    Construction:
        1. ``PI0Adapter(cfg=make_pi0_subcfg_view(cfg))``
        2. ``load_processor(None)`` — populates ``_processor`` / ``_pi0_config``
           required by ``extract_image_embeddings*``.
        3. ``create_model(...)`` — builds the ``PI0Pytorch`` nn.Module.
        4. ``load_weights(...)`` — loads from ``cfg.model.pi0.pretrained_path``
           (skipped silently if path is empty/missing, matching adapter behaviour).
        5. If ``cfg.model.pi0_checkpoint_path`` is non-empty, additionally call
           ``load_frozen_state_dict(path)`` + ``model.load_state_dict(strict=False)``
           (mirrors the td3 frozen-ModuleSpec ckpt loading).
        6. Freeze all parameters (``requires_grad_(False)``), set ``eval()``.
    """

    def __init__(self, *, cfg):
        # Retained for parity with the sibling JaxPi0Extractor (which reads cfg
        # at extract time) and for future use; not an accidental field.
        self.cfg = cfg
        self._pi0_adapter = PI0Adapter(cfg=make_pi0_subcfg_view(cfg))

        # load_processor populates self._pi0_adapter._processor and _pi0_config,
        # which are required by extract_image_embeddings* (via
        # convert_wallx_to_observation).  action_statistic_dof=None is fine here
        # since we do not need the action tokenizer.
        self._pi0_adapter.load_processor(None)

        self._model = self._pi0_adapter.create_model(
            processor=None,
            tokenizer_mixin=None,
            model_config=cfg.model.pi0,
        )

        # Primary weight load: from pretrained_path (encdec + td3 both do this).
        self._pi0_adapter.load_weights(
            self._model,
            normalizer_action=None,
            normalizer_propri=None,
        )

        # Secondary weight load: from pi0_checkpoint_path if set (td3 path only).
        ckpt = getattr(cfg.model, "pi0_checkpoint_path", None)
        if ckpt:
            self._model.load_state_dict(load_frozen_state_dict(ckpt), strict=False)

        # Freeze: base policy is always static during RL training.
        for p in self._model.parameters():
            p.requires_grad_(False)
        self._model.eval()

    # ------------------------------------------------------------------
    # BasePolicyExtractor interface
    # ------------------------------------------------------------------

    def extract_image_embeddings(self, batch: dict) -> torch.Tensor:
        """Return z_images (B, n_image_tokens, dim) without action sampling."""
        with torch.no_grad():
            return self._pi0_adapter.extract_image_embeddings(self._model, batch)

    def extract_image_embeddings_and_sample_ref(
        self, batch: dict, *, sample_seed: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        """Return {"z_images": ..., "ref_actions": ...}; sample_seed=None → stochastic."""
        with torch.no_grad():
            return self._pi0_adapter.extract_image_embeddings_and_sample_ref(
                self._model, batch, sample_seed=sample_seed
            )

    def to(self, device, dtype=None) -> "TorchPi0Extractor":
        """Move / cast the underlying model; returns self."""
        if dtype is None:
            self._model = self._model.to(device)
        else:
            self._model = self._model.to(device, dtype=dtype)
        return self

    def eval(self) -> "TorchPi0Extractor":
        """Set the underlying model to eval mode; returns self."""
        self._model.eval()
        return self
