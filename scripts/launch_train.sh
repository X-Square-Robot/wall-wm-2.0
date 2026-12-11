#!/usr/bin/env bash
# Usage: launch_train.sh <node_rank>
set -euo pipefail
XSQUARE_SOURCE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${VGA_RUN_ENV:-${XSQUARE_SOURCE_ROOT}/scripts/run_env_formal_qkv.sh}"
export NODE_RANK="${1:?node rank required}"

# Prevent orphaned workers from previous experiments from consuming the
# container's memory before a new run starts. Match only this environment and
# only processes already reparented to PID 1.
cleanup_stale_workers() {
  [[ -n "${VGA_CONDA_ENV}" ]] || return 0
  local pattern="${VGA_CONDA_ENV}"
  local pids
  pids=$(ps -eo pid,ppid,args | awk -v root="$pattern" '$2 == 1 && index($0, root) {print $1}')
  if [ -n "$pids" ]; then
    echo "[Safety] cleaning stale workers: $pids"
    kill $pids 2>/dev/null || true
    sleep 2
    pids=$(ps -eo pid,ppid,args | awk -v root="$pattern" '$2 == 1 && index($0, root) {print $1}')
    if [ -n "$pids" ]; then
      kill -9 $pids 2>/dev/null || true
    fi
  fi
}

cleanup_stale_workers
cd "$VGA_MOT_ROOT"

train_yaml="$("$PYTHON" tools/prepare_training.py --capture-provenance)"
echo "train_yaml=$train_yaml"

local_addr="$(hostname -I | awk '{print $1}')"
echo "node_rank=$NODE_RANK local_addr=$local_addr world=$WALLX_EXPECT_WORLD_SIZE"

if [[ "${NNODES}" -gt 1 ]]; then
  # Static rendezvous does not assign ranks dynamically, so node_rank=0 is
  # unambiguously the master. Share NCCL's explicit OOB interface with Gloo.
  if [[ -n "${NCCL_SOCKET_IFNAME:-}" && -z "${GLOO_SOCKET_IFNAME:-}" ]]; then
    export GLOO_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME}"
  fi
fi

mkdir -p "$SAVE_PATH"
rdzv_args=(--standalone)
if [[ "${NNODES}" -gt 1 ]]; then
  rdzv_args=(
    --rdzv_backend=static
    --master_addr="${MASTER_ADDR}"
    --master_port="${MASTER_PORT}"
    --rdzv_id="${RDZV_ID}"
  )
fi
setsid "$PYTHON" -m torch.distributed.run \
  --nproc_per_node="$NPROC" --nnodes="$NNODES" --node_rank="$NODE_RANK" \
  "${rdzv_args[@]}" \
  tools/train.py --config "$train_yaml" --log_to_file &
train_pid=$!
echo "$train_pid" > "$SAVE_PATH/train.pid"
ps -o pgid= -p "$train_pid" | tr -d ' ' > "$SAVE_PATH/train.pgid"

"$VGA_MOT_ROOT/scripts/rss_watchdog.sh" "$train_pid" "$SAVE_PATH" &
watchdog_pid=$!
echo "$watchdog_pid" > "$SAVE_PATH/rss_watchdog.pid"

cleanup_on_exit() {
  status=$?
  trap - EXIT INT TERM
  if kill -0 "$train_pid" 2>/dev/null; then
    kill -TERM -- -"$train_pid" 2>/dev/null || true
  fi
  kill "$watchdog_pid" 2>/dev/null || true
  cleanup_stale_workers
  exit "$status"
}
trap cleanup_on_exit EXIT INT TERM

set +e
wait "$train_pid"
status=$?
set -e
exit "$status"
