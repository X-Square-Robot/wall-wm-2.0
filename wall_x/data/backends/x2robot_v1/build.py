"""x2robot_dataset v1 backend entry.

Wraps ``load_wallx_dataset`` into the unified ``DataBundle`` shape.
v1's ``_V1DatasetWrapper`` exposes ``get_train_dataloader`` /
``global_train_iters`` / ``set_epoch`` (no-op), which this module
adapts into the ``DataBundle`` fields.

Resume state is read from ``ctx.resume_state`` (populated upstream
by the trainer via :func:`wall_x.data.backends.x2robot_v1.resume.load_episode_indices`).
If ``ctx.resume_state`` is ``None``, pool offsets default to 0.
"""

from __future__ import annotations

from wall_x.data._bundle import DataBundle
from wall_x.data._protocol import BuildContext
from wall_x.data.backends.x2robot_v1.processor import load_wallx_dataset
from wall_x.data.backends.x2robot_v1.resume import resolve_pool_start_indices


def build(cfg, ctx: BuildContext) -> DataBundle:
    """Build the v1 dataset and return it as a ``DataBundle``."""
    from wall_x.trainer.adapters.base_adapter import load_x2r_data_config

    data_config = load_x2r_data_config(cfg)
    if data_config is None:
        raise RuntimeError(
            "x2robot_v1 backend requires an X2RDataConfig, but "
            "load_x2r_data_config returned None (check cfg.data.dataset_type)."
        )

    # x2robot_dataset's worker subprocess uses ``dataset_config_path`` to
    # both (a) watch for hot-reload via ``_monitor_config`` and (b) re-parse
    # the dataset to populate ``episode_containers``. In Path C (inline
    # ``data.dataset_path`` in TrainConfig) we have no on-disk yaml file
    # for it to read, so we materialize one to a temp path. The temp file
    # mirrors the legacy v1 sources yaml schema (``dataset_path: [...]``)
    # which ``parse_dataset`` understands; an empty/missing file would
    # leave ``episode_containers`` empty and ``_process_data_v2`` would
    # wait forever.
    if not getattr(data_config, "dataset_config_path", None):
        # ``data_config`` is the closed-source ``X2RDataConfig`` which
        # does not carry the dataset_path list as an attribute (it
        # resolves the list dynamically by reading dataset_config_path).
        # Pull from typed TrainConfig instead — either top-level
        # cfg.dataset_path (legacy yaml) or cfg.data.dataset_path
        # (new yaml schema, post v1-config refactor).
        ds_path = getattr(cfg, "dataset_path", None) or getattr(
            cfg.data, "dataset_path", None
        )
        if ds_path:
            import atexit
            import os
            import tempfile

            import yaml

            # delete=False because the file's path is consumed by
            # X2RDataConfig later in this function, possibly across forked
            # workers. We schedule cleanup on process exit instead so the
            # path stays valid for the lifetime of the run but doesn't leak
            # into /tmp on long training jobs.
            tmp = tempfile.NamedTemporaryFile(
                mode="w",
                suffix=f"_v1_inline_sources_rank{ctx.rank}.yml",
                prefix="wallx_",
                delete=False,
            )
            yaml.safe_dump({"dataset_path": list(ds_path)}, tmp)
            tmp.close()
            os.chmod(tmp.name, 0o644)
            data_config.dataset_config_path = tmp.name

            def _cleanup_inline_sources(path=tmp.name):
                try:
                    os.unlink(path)
                except OSError:
                    pass

            atexit.register(_cleanup_inline_sources)
        else:
            raise RuntimeError(
                "x2robot_v1 backend has no data source: set either "
                "data.dataset_path (inline list) or data.dataset_config_path "
                "(external yaml) in TrainConfig."
            )

    resume_batches = 0
    resume_state = ctx.resume_state or {}
    if resume_state.get("resume_batches"):
        resume_batches = resume_state["resume_batches"]
        ec_ckpt = resume_state.get("episode_container_checkpoint_path")
        if ec_ckpt:
            data_config.episode_container_checkpoint_path = ec_ckpt

    primary, secondary = resolve_pool_start_indices(
        data_config,
        resume_state.get("indices"),
        resume_batches,
    )

    wrapper = load_wallx_dataset(
        data_config=data_config,
        model_config=ctx.model_config,
        processor=ctx.processor,
        tokenizer_mixin=ctx.tokenizer_mixin,
        normalizer_action=ctx.normalizer_action,
        normalizer_propri=ctx.normalizer_propri,
        primary_pool_start_index=primary,
        secondary_pool_start_index=secondary,
        rank=ctx.rank,
        world_size=ctx.world_size,
        resume_batches=resume_batches,
    )

    train_loader = wrapper.get_train_dataloader()
    val_loader = (
        wrapper.get_val_dataloader() if hasattr(wrapper, "get_val_dataloader") else None
    )
    train_iters = wrapper.global_train_iters.value
    val_iters = (
        wrapper.global_val_iters.value if hasattr(wrapper, "global_val_iters") else 0
    )

    return DataBundle(
        dataset=wrapper,
        train_loader=train_loader,
        val_loader=val_loader,
        train_iters=train_iters,
        val_iters=val_iters,
        set_epoch=wrapper.set_epoch,
    )


__all__ = ["build"]
