#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
: "${PYTHON:?Set PYTHON to a PyTorch/CUDA interpreter}"
root="$(mktemp -d /tmp/wall-wm-2.0-native-fsdp.XXXXXX)"
"${PYTHON}" scripts/uni/make_demo.py \
  --output "${root}/demo" --height 32 --width 32 --action-dim 7
export UNI_DEMO="${root}/demo" UNI_OUTPUT="${root}/output"
export TORCH_COMPILE_DISABLE=1 AR_WAM_ATTN_BACKEND=sdpa_varlen_loop
printf 'uni unified FSDP smoke root: %s\n' "${root}"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}" NNODES=1 \
  bash scripts/train.sh configs/models/uni/tiny_gpu.yaml
