#!/usr/bin/env python3
"""
FSDP Training Entry Point
Launch with torchrun:
    torchrun --nproc_per_node=8 --master_port=29500 train_fsdp.py --config config.yaml
"""

import argparse
import dataclasses
import logging
import os
import sys
import torch
from datetime import datetime, timedelta
from wall_x.config.loader import load_config as load_typed_config
from wall_x.trainer.fsdp_trainer import (
    FSDPTrainer,
    cleanup_distributed,
    is_main_process,
)
from wall_x.distributed import init_sequence_parallel, destroy_parallel_groups
import wandb

logger = logging.getLogger(__name__)

DEFAULT_DISTRIBUTED_TIMEOUT_SECONDS = 7200


def get_distributed_timeout() -> timedelta:
    """Return the timeout used by PyTorch distributed collectives.

    Dataset cold-cache discovery can take substantially different amounts of
    time on different ranks.  The default ProcessGroupNCCL timeout is only ten
    minutes, so a fast rank may time out in ``all_gather_object`` while another
    rank is still scanning a large topic.
    """
    raw_timeout = os.environ.get(
        "TORCH_DISTRIBUTED_TIMEOUT",
        str(DEFAULT_DISTRIBUTED_TIMEOUT_SECONDS),
    )
    try:
        timeout_seconds = int(raw_timeout)
    except ValueError as exc:
        raise ValueError(
            "TORCH_DISTRIBUTED_TIMEOUT must be a positive integer number of "
            f"seconds, got {raw_timeout!r}"
        ) from exc
    if timeout_seconds <= 0:
        raise ValueError(
            "TORCH_DISTRIBUTED_TIMEOUT must be a positive integer number of "
            f"seconds, got {raw_timeout!r}"
        )
    return timedelta(seconds=timeout_seconds)


class TeeOutput:
    """Write output to both the terminal and a file.

    Stands in for ``sys.stdout`` / ``sys.stderr``, so it also answers the parts of
    the stream protocol libraries probe: ``fileno()`` (the juicefs SDK runs
    ``faulthandler.enable(file=sys.stderr)`` at import, which needs a real
    descriptor -- the terminal's), ``isatty()`` and ``encoding``.
    """

    def __init__(self, file_path, mode="w", terminal=None):
        self.terminal = terminal if terminal is not None else sys.stdout
        self.log = open(file_path, mode)
        self._owner_pid = os.getpid()

    def write(self, message):
        if os.getpid() != self._owner_pid:
            # Fork children must not acquire the parent's buffered IO locks.
            # Both descriptors are inherited and share the file offset; direct
            # writes avoid replaying any buffered parent data at child exit.
            payload = message.encode(self.encoding or "utf-8", errors="replace")
            for fd in (self.terminal.fileno(), self.log.fileno()):
                remaining = memoryview(payload)
                while remaining:
                    remaining = remaining[os.write(fd, remaining):]
            return
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        if os.getpid() != self._owner_pid:
            # Child writes above are unbuffered; flushing inherited buffers
            # may wait forever on a lock held by a vanished parent thread.
            return
        self.terminal.flush()
        self.log.flush()

    def fileno(self):
        return self.terminal.fileno()

    def isatty(self):
        return False

    @property
    def encoding(self):
        return getattr(self.terminal, "encoding", "utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="FSDP Training Script")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to training config YAML file",
    )
    parser.add_argument(
        "--unknown-config-fields",
        choices=("error", "warn"),
        default="error",
        help="Unknown YAML fields fail closed by default; 'warn' is only for migration diagnostics.",
    )
    # FSDP specific overrides
    parser.add_argument(
        "--fsdp_sharding_strategy",
        type=str,
        default=None,
        choices=[
            "full_shard",
            "shard_grad_op",
            "hybrid_shard",
            "_hybrid_shard_zero2",
        ],
        help="Legacy sharding strategy override for the active distributed backend",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Enable debug mode: reduces buffer size, sets log/save path to debug.",
    )
    parser.add_argument(
        "--wandb_offline",
        type=str,
        default=None,
        help="Whether to run wandb in offline mode (overrides config).",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        default=False,
        help="Whether to visualize samples during training.",
    )
    parser.add_argument(
        "--log_to_file",
        action="store_true",
        default=False,
        help="Whether to redirect stdout and stderr to log files.",
    )
    return parser.parse_args()


def load_config(config_path: str, cli_args=None):
    """Load configuration from YAML file into TrainConfig."""
    return load_typed_config(
        config_path,
        cli_args=cli_args,
        unknown_fields=getattr(cli_args, "unknown_config_fields", "error"),
    )


def _should_redirect_logs_to_file(args) -> bool:
    """Only rank 0 may redirect stdout/stderr to the shared log file.

    Called before dist.init_process_group(), so is_main_process()/get_rank()
    would report rank 0 on EVERY process here and gate nothing -- use the
    torchrun-provided RANK env var instead (the same fallback DistributedLogger
    uses before dist is initialized). Without this, every rank independently
    opens the identical log_file path in "w" mode and races on it.
    """
    return bool(args.log_to_file) and int(os.environ.get("RANK", 0)) == 0


def setup_logger(cfg):
    """Setup wandb logger if enabled"""
    log = cfg.logging
    if log.use_wandb and is_main_process():
        logger.info(
            "rank %s is initializing wandb , is main process %s",
            torch.distributed.get_rank(),
            is_main_process(),
        )
        wandb_run = wandb.init(
            project=log.log_project,
            name=log.log_name,
            entity=log.log_entity,
            config=dataclasses.asdict(cfg),
            save_code=False,
            force=False,
            mode="offline" if log.wandb_offline else "online",
        )
        logger.info("Wandb Initialized")
        return wandb_run
    return None


def print_fsdp_config(cfg):
    """Print FSDP configuration"""
    if is_main_process():
        dist = cfg.distributed
        logger.info("%s", "=" * 60)
        logger.info("Distributed Configuration:")
        logger.info("  backend: %s", dist.backend)
        active = dist.dmuon if dist.backend == "dmuon" else dist.fsdp
        logger.info("  sharding_strategy: %s", active.sharding_strategy)
        logger.info("  hsdp_replicate_size: %s", active.hsdp_replicate_size)
        logger.info("%s", "=" * 60)


def main():
    args = parse_args()

    # Redirect logs to files only on the main process to avoid write races.
    if _should_redirect_logs_to_file(args):
        import yaml as _yaml

        with open(args.config, "r") as f:
            _tmp = _yaml.safe_load(f)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # support both old (save_path) and new (checkpoint.save_path) schema
        log_dir = _tmp.get("save_path") or _tmp.get("checkpoint", {}).get(
            "save_path", "./ckpt"
        )
        log_dir = os.path.expandvars(log_dir)
        if args.debug:
            log_dir = "./ckpt/debug"
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f"training_log_{timestamp}.log")
        sys.stdout = TeeOutput(log_file, mode="w")
        sys.stderr = TeeOutput(log_file.replace(".log", "_stderr.log"), mode="w")
        logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
        logger.info("\n%s", "=" * 80)
        logger.info("LOG TO FILE MODE: All output will be saved to:")
        logger.info("  STDOUT: %s", log_file)
        logger.info("  STDERR: %s", log_file.replace(".log", "_stderr.log"))
        logger.info("%s\n", "=" * 80)
    else:
        logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    # Determinism (incl. the cublas workspace pin) is config-driven and applied
    # in seed_all() from hyperparams.deterministic_algorithms.
    torch.cuda.init()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    distributed_timeout = get_distributed_timeout()
    logger.info(
        "Initializing NCCL process group with timeout=%ss",
        int(distributed_timeout.total_seconds()),
    )
    torch.distributed.init_process_group(
        "nccl",
        device_id=device,
        timeout=distributed_timeout,
    )
    cfg = load_config(args.config, cli_args=args)
    # Build SP + DP process groups before the FSDP2 device mesh (constructed in
    # FSDPTrainer). Called unconditionally so get_dp_rank()/get_dp_world_size()
    # are valid even when sp_size==1 (the data sampler reads them).
    init_sequence_parallel(cfg.distributed.sp_size)
    wandb_run = setup_logger(cfg)
    print_fsdp_config(cfg)

    try:
        trainer = FSDPTrainer(
            train_config=cfg,
            wandb_run=wandb_run,
        )
        trainer.fit()
        try:
            trainer.shutdown_data()
        except Exception:
            logger.exception("Data loader shutdown failed; continuing to process exit")

    except Exception as e:
        logger.exception("Training failed with error: %s", e)
        # A rank that raises mid-collective (OOM in the step, a failed save inside
        # the FSDP state-dict gather) must not tear the process group down: the
        # other ranks are still inside that collective, destroy_process_group waits
        # for them, and torchrun -- which only reacts to a worker EXITING -- never
        # kills the job (observed verification runs sat like that until killed
        # by hand; on the platform it holds the nodes to the wall-clock limit). Flush
        # what we have and exit hard; torchrun then takes the other ranks down.
        if wandb_run is not None:
            try:
                wandb_run.finish(exit_code=1)
            except Exception:
                pass
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
        os._exit(1)

    destroy_parallel_groups()
    cleanup_distributed()
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
