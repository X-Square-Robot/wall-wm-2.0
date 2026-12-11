#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export PYTHONDONTWRITEBYTECODE=1
export TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-1}"
export AR_WAM_ATTN_BACKEND="${AR_WAM_ATTN_BACKEND:-sdpa_varlen_loop}"
export UNI_DEMO="${UNI_DEMO:-/tmp/wall-wm-2.0-unused-demo}"
export UNI_OUTPUT="${UNI_OUTPUT:-/tmp/wall-wm-2.0-unused-output}"
if [[ -n "${UNI_SOURCE_ROOT:-}" ]]; then
    export PYTHONPATH="${UNI_SOURCE_ROOT}:${PYTHONPATH}"
fi
"${PYTHON}" -m compileall -q wall_x tools scripts/uni tests/uni
"${PYTHON}" -m pytest -q tests/uni --disable-warnings
"${PYTHON}" -m pytest -q tests/vap --disable-warnings
"${PYTHON}" -m pytest -q tests/test_unified_infrastructure.py --disable-warnings
"${PYTHON}" -m pytest -q tests --ignore=tests/vap --ignore=tests/uni \
  --ignore=tests/test_unified_infrastructure.py --disable-warnings
