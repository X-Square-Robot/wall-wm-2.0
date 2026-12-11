"""RLT → PI0 config-view glue.

``model_type='rlt'`` 时 ``cfg.model`` 是 ``RLTModelConfig``, 真正的
``PI0ModelConfig`` 嵌在 ``cfg.model.pi0``. ``PI0Adapter`` 直接读
``self.cfg.model.{processor_path, pretrained_path, ...}``, 所以把一个
``RLTModelConfig`` 直接喂给它会 ``AttributeError``. ``make_pi0_subcfg_view``
返回一个只换 ``model`` 属性、其余转发的只读视图, 供 ``RLTEncDecAdapter`` /
``RLTTD3Adapter`` 在 wiring ``self._pi0_adapter`` 时使用.

(属 RLT 专用胶水, 因此放在 ``wall_x.rl`` 包内, 不动共享 trainer adapter.)
"""


class _PI0SubCfgView:
    """Read-only cfg view that exposes ``cfg.model`` as ``rlt_cfg.model.pi0``.

    ``PI0Adapter`` reads its model fields via ``self.cfg.model.{processor_path,
    pretrained_path, paligemma_variant, ...}`` directly. Under RLT
    (``model_type='rlt'``), ``cfg.model`` is a ``RLTModelConfig`` whose top-level
    fields are nested sub-configs (``encoder`` / ``actor`` / ``critic`` /
    ``pi0``) — the actual PI0ModelConfig lives at ``cfg.model.pi0``. Without
    this view, ``PI0Adapter.load_processor`` would raise
    ``AttributeError: 'RLTModelConfig' object has no attribute 'processor_path'``.

    The view only swaps the ``model`` attribute. All other attribute accesses
    (``task`` / ``data`` / ``distributed`` / ``hyperparams`` / the
    ``action_dim`` property / ``_raw_data`` / ``_raw_yaml`` / ``dataset_path``)
    are forwarded to the full RLT cfg unchanged.
    """

    def __init__(self, full_cfg):
        # bypass __getattr__ during init (self.model and self._full both need
        # the real instance dict)
        object.__setattr__(self, "_full", full_cfg)
        object.__setattr__(self, "model", full_cfg.model.pi0)

    def __getattr__(self, name):
        # Only fires when name is not in instance dict (i.e., not 'model' / '_full').
        return getattr(self._full, name)


def make_pi0_subcfg_view(rlt_cfg):
    """Construct a ``_PI0SubCfgView`` over ``rlt_cfg`` so that a ``PI0Adapter``
    instantiated as ``PI0Adapter(cfg=make_pi0_subcfg_view(rlt_cfg))`` reads the
    correct ``cfg.model.*`` fields (i.e., the ``pi0`` sub-config of an
    ``RLTModelConfig``). Used by ``RLTEncDecAdapter`` and ``RLTTD3Adapter``
    when wiring their internal ``self._pi0_adapter`` delegate."""
    return _PI0SubCfgView(rlt_cfg)
