#!/usr/bin/env bash
# Exact two-process FSDP resume: full 4 steps vs. 2 -> restore -> 4.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
: "${PYTHON:?Set PYTHON to a PyTorch/CUDA interpreter}"
root="$(mktemp -d /tmp/wall-wm-2.0-uni-resume.XXXXXX)"
export UNI_DEMO="${root}/demo"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export TORCH_COMPILE_DISABLE=1 AR_WAM_ATTN_BACKEND=sdpa_varlen_loop
"${PYTHON}" scripts/uni/make_demo.py \
  --output "${root}/demo" --height 32 --width 32 --action-dim 7
"${PYTHON}" - "${root}" <<'PY'
import sys, yaml
root = sys.argv[1]
cfg = yaml.safe_load(open('configs/models/uni/tiny_gpu.yaml'))
cfg['debug']['max_steps'] = 2
yaml.safe_dump(cfg, open(root + '/stop2.yaml', 'w'), sort_keys=False)
cfg['debug']['max_steps'] = 4
cfg['checkpoint']['resume_from'] = root + '/resumed/0_2'
cfg['checkpoint']['require_training_state'] = True
cfg['checkpoint']['restore_dataset_state'] = True
yaml.safe_dump(cfg, open(root + '/resume.yaml', 'w'), sort_keys=False)
PY
export UNI_OUTPUT="${root}/full"
NPROC_PER_NODE=2 NNODES=1 bash scripts/train.sh \
  configs/models/uni/tiny_gpu.yaml > "${root}/full.log" 2>&1
export UNI_OUTPUT="${root}/resumed"
NPROC_PER_NODE=2 NNODES=1 bash scripts/train.sh \
  "${root}/stop2.yaml" > "${root}/stop2.log" 2>&1
export UNI_OUTPUT="${root}/resumed-final"
NPROC_PER_NODE=2 NNODES=1 bash scripts/train.sh \
  "${root}/resume.yaml" > "${root}/resume.log" 2>&1
"${PYTHON}" - "${root}" <<'PY'
import sys, torch
from safetensors.torch import load_file
root = sys.argv[1]
full = load_file(root + '/full/0_4/model.safetensors')
resumed = load_file(root + '/resumed-final/0_4/model.safetensors')
assert full.keys() == resumed.keys()
for key in full:
    torch.testing.assert_close(full[key], resumed[key], rtol=0, atol=0)
print(f'EXACT_RESUME_OK tensors={len(full)} root={root}')
PY
