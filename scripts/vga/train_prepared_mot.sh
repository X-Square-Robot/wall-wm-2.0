#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
cd "${VGA_MOT_ROOT}"
if [[ $# -gt 0 ]]; then
    echo 'Usage: [environment overrides] bash scripts/train.sh' >&2
    exit 2
fi
export NODE_RANK="${NODE_RANK:-${RANK:-0}}"
unset WORLD_SIZE RANK LOCAL_RANK || true
export NNODES="${NNODES:-1}" NPROC="${NPROC:-8}"
[[ "${NNODES}" -gt 0 && "${NPROC}" -gt 0 && "${NODE_RANK}" -ge 0 && "${NODE_RANK}" -lt "${NNODES}" ]]
prepare_mode=--capture-provenance
if [[ "${DRY_RUN:-0}" == 1 || "${PREPARE_ONLY:-0}" == 1 ]]; then
    prepare_mode=--config-only
fi
train_yaml="$("${PYTHON}" tools/prepare_training.py "${prepare_mode}")"
if [[ "${PREPARE_ONLY:-0}" == 1 ]]; then
    printf '%s\n' "${train_yaml}"
    exit 0
fi
export WALLX_EXPECT_WORLD_SIZE="$(( NNODES * NPROC ))"
cmd=("${PYTHON}" -m torch.distributed.run --nproc_per_node="${NPROC}")
if [[ "${NNODES}" -gt 1 ]]; then
    : "${MASTER_ADDR:?Multi-node training requires MASTER_ADDR}"
    cmd+=(--nnodes="${NNODES}" --node_rank="${NODE_RANK}"
          --rdzv_backend=static --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT:-29500}"
          --rdzv_id="${RDZV_ID:-vga_mot_14b}")
    if [[ -n "${NCCL_SOCKET_IFNAME:-}" && -z "${GLOO_SOCKET_IFNAME:-}" ]]; then
        export GLOO_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME}"
    fi
else
    cmd+=(--nnodes=1 --node_rank=0 --rdzv_backend=static
          --master_addr=127.0.0.1
          --master_port="${MASTER_PORT:-29500}"
          --rdzv_id="${RDZV_ID:-vga_mot_14b}")
fi
cmd+=(tools/train.py --config "${train_yaml}" --log_to_file)
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf 'World size: %s\nCommand: ' "${WALLX_EXPECT_WORLD_SIZE}"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi
"${PYTHON}" tools/check_vga_runtime.py --train-config "${train_yaml}"
source scripts/python_runtime.sh
export TORCH_DISTRIBUTED_TIMEOUT="${TORCH_DISTRIBUTED_TIMEOUT:-7200}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "${SAVE_PATH}/logs"
renderer_pid=''
if [[ "${NODE_RANK}" == 0 ]]; then
    CUDA_VISIBLE_DEVICES='' "${PYTHON}" tools/render_action_curves.py \
        --vis-dir "${SAVE_PATH}/vis" --parent-pid "$$" \
        >> "${SAVE_PATH}/logs/action_curves.log" 2>&1 &
    renderer_pid=$!
fi
trap '[[ -z "${renderer_pid}" ]] || kill "${renderer_pid}" 2>/dev/null || true' EXIT
"${cmd[@]}"
