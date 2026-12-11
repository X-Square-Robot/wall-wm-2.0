#!/usr/bin/env bash
# Unified runtime environment. Model-specific launchers may add their own flags.
XSQUARE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export XSQUARE_ROOT
export PYTHON="${PYTHON:-python3}"
export PYTHONPATH="${XSQUARE_ROOT}:${XSQUARE_ROOT}/third_party/x2robot_dataset_v2:${XSQUARE_ROOT}/third_party/dmuon:${XSQUARE_ROOT}/third_party/harrix/python:${XSQUARE_ROOT}/third_party/x2robot_utils/python${PYTHONPATH:+:${PYTHONPATH}}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
# Backward-compatible names consumed by the original VGA preparation tools.
export VGA_MOT_ROOT="${XSQUARE_ROOT}"
export DATALIST_ROOT="${DATALIST_ROOT:-}"
export WALLX_MODEL_ROOT="${WALLX_MODEL_ROOT:-${XSQUARE_ROOT}/models}"
export RUN_ROOT="${RUN_ROOT:-${XSQUARE_ROOT}/runs}"
export SAVE_PATH="${SAVE_PATH:-${RUN_ROOT}/wan22_ti2v5b}"
export PREPARE_CACHE_ROOT="${PREPARE_CACHE_ROOT:-${RUN_ROOT}/prepared}"
export CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${RUN_ROOT}}"
export DATA_ROOT="${DATA_ROOT:-}"
export AV_SYNC_SOURCE_ANCHORS="${AV_SYNC_SOURCE_ANCHORS:-[]}"
export JFS_FUSE_ROOT="${JFS_FUSE_ROOT:-${DATA_ROOT}}"
export JFS_VOLUME_MAP="${JFS_VOLUME_MAP:-{\}}"
export TRAIN_TEMPLATE="${TRAIN_TEMPLATE:-${XSQUARE_ROOT}/configs/models/vga/optimized_infra.yaml}"
export DATA_TEMPLATE="${DATA_TEMPLATE:-${XSQUARE_ROOT}/configs/models/vga/data_direct.yaml}"
export CAPTION_REAL_RESOURCE_BUNDLE="${CAPTION_REAL_RESOURCE_BUNDLE:-caption_real_v2}"
export SOURCE_OVERLAY="${SOURCE_OVERLAY:-caption_real_window_motion_jfs_v1}"
export X2ROBOT_ACTION_CACHE_MAX_MIB="${X2ROBOT_ACTION_CACHE_MAX_MIB:-64}"
export X2ROBOT_ACTION_CACHE_MAX_ENTRIES="${X2ROBOT_ACTION_CACHE_MAX_ENTRIES:-64}"
export WALLX_FUSED_POINTWISE="${WALLX_FUSED_POINTWISE:-0}"
if [[ -n "${JFS_SDK_PATH:-}" ]]; then
    printf 'JFS_SDK_PATH is unsupported; install runtime dependencies as packages.\n' >&2
    return 1
fi
