#!/usr/bin/env bash
# Shared VGA-MoT job defaults. Callers may override paths and topology.
XSQUARE_SOURCE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export VGA_MOT_ROOT="${VGA_MOT_ROOT:-${XSQUARE_SOURCE_ROOT}}"
export VGA_CONDA_ENV="${VGA_CONDA_ENV:-${CONDA_PREFIX:-}}"
if [[ -z "${VGA_CONDA_ENV}" ]]; then
    export PYTHON="${PYTHON:-python3}"
elif [[ -f "${VGA_CONDA_ENV}/bin/activate" ]]; then
    source "${VGA_CONDA_ENV}/bin/activate"
    export PYTHON="${VGA_CONDA_ENV}/bin/python"
else
    printf 'VGA_CONDA_ENV must name an existing Python environment: %s\n' "${VGA_CONDA_ENV}" >&2
    return 1
fi
export CONDA_PREFIX="${CONDA_PREFIX:-}"
export PS1="${PS1:-}"
export _CONDA_SHELL_FLAVOR="${_CONDA_SHELL_FLAVOR:-bash}"
export WALLX_MODEL_ROOT="${WALLX_MODEL_ROOT:-${VGA_MOT_ROOT}/models}"
export DATA_ROOT="${DATA_ROOT:-}"
export RUN_ROOT="${RUN_ROOT:-${VGA_MOT_ROOT}/runs}"
export RUN_ID="${RUN_ID:-vga_mot_formal_qkv}"
export SAVE_PATH="${SAVE_PATH:-${RUN_ROOT}/${RUN_ID}}"
export PREPARE_CACHE_ROOT="${PREPARE_CACHE_ROOT:-${RUN_ROOT}/prepared}"
export TRAIN_TEMPLATE="${TRAIN_TEMPLATE:-${VGA_MOT_ROOT}/configs/models/vga/optimized_infra.yaml}"
export DATA_TEMPLATE="${DATA_TEMPLATE:-${VGA_MOT_ROOT}/configs/models/vga/data_direct.yaml}"
export DATALIST_ROOT="${DATALIST_ROOT:-}"
export CAPTION_REAL_RESOURCE_BUNDLE=caption_real_v2
export SOURCE_OVERLAY=caption_real_window_motion_jfs_v1

export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT,NET}"
unset NCCL_NET
if [[ -n "${VGA_RDMA_LIB:-}" ]]; then
    export LD_LIBRARY_PATH="${VGA_RDMA_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${NCCL_SOCKET_IFNAME}}"
if [[ "${NNODES:-2}" -gt 1 ]]; then
    : "${MASTER_ADDR:?Set MASTER_ADDR to the rendezvous host}"
fi
export MASTER_ADDR="${MASTER_ADDR:-}"
export MASTER_PORT="${MASTER_PORT:-29690}"
export RDZV_ID="${RDZV_ID:-vga_mot_formal_qkv}"
export NNODES="${NNODES:-2}"
export NPROC="${NPROC:-8}"
export WALLX_EXPECT_WORLD_SIZE="$((NNODES * NPROC))"
export TORCH_DISTRIBUTED_TIMEOUT=7200
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export MALLOC_ARENA_MAX=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export X2ROBOT_ACTION_CACHE_MAX_MIB=64
export X2ROBOT_ACTION_CACHE_MAX_ENTRIES=64
export WALLX_FUSED_POINTWISE=1
export WALLX_VAE_FULL_SEQUENCE=1
export PYTHONDONTWRITEBYTECODE=1

source "${VGA_MOT_ROOT}/scripts/env.sh"
export WALLX_MOT_HISTORY_FAST_ATTENTION=0
export WALLX_MOT_HISTORY_COMPACT=0
export WALLX_MOT_FRAME_SPARSE=0
export WALLX_MOT_COMPILE_BLOCKS=0
export WALLX_MOT_COMPILE_CUDAGRAPHS=0
export WALLX_POINTWISE_CUDAGRAPHS=0
export WALLX_CROSS_KV_PACKED=0
export WALLX_FSDP_ROOT_SHARD=0
export WALLX_FSDP_JOINT_BLOCK=0
