#!/usr/bin/env bash
# Unified model-agnostic torchrun launcher.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
if [[ $# -lt 1 ]]; then
    echo 'Usage: bash scripts/train.sh CONFIG.yaml [trainer args...]' >&2
    exit 2
fi
config=$1
shift
cd "${XSQUARE_ROOT}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export NNODES="${NNODES:-1}"
export NODE_RANK="${NODE_RANK:-0}"
export WALLX_EXPECT_WORLD_SIZE="${WALLX_EXPECT_WORLD_SIZE:-$((NNODES * NPROC_PER_NODE))}"
cmd=("${PYTHON}" -m torch.distributed.run --nproc_per_node="${NPROC_PER_NODE}")
if [[ "${NNODES}" -gt 1 ]]; then
    : "${MASTER_ADDR:?Multi-node training requires MASTER_ADDR}"
    cmd+=(--nnodes="${NNODES}" --node_rank="${NODE_RANK}"
          --rdzv_backend=static --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT:-29500}"
          --rdzv_id="${RDZV_ID:-wall_wm_2_0_training}")
    # Some images resolve hostnames to loopback. Static rendezvous avoids the
    # c10d dynamic-host heuristic, while Gloo shares NCCL's OOB interface.
    if [[ -n "${NCCL_SOCKET_IFNAME:-}" && -z "${GLOO_SOCKET_IFNAME:-}" ]]; then
        export GLOO_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME}"
    fi
else
    cmd+=(--nnodes=1 --node_rank=0 --rdzv_backend=static
          --master_addr=127.0.0.1
          --master_port="${MASTER_PORT:-29500}"
          --rdzv_id="${RDZV_ID:-wall_wm_2_0_training}")
fi
cmd+=(tools/train.py --config "${config}" "$@")
printf 'Unified train: model config=%s world=%s\n' "${config}" "${WALLX_EXPECT_WORLD_SIZE}"
printf '%q ' "${cmd[@]}"; printf '\n'
if [[ "${DRY_RUN:-0}" == 1 ]]; then exit 0; fi
export TORCH_DISTRIBUTED_TIMEOUT="${TORCH_DISTRIBUTED_TIMEOUT:-7200}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
exec "${cmd[@]}"
