#!/usr/bin/env bash
# Single-node VAP SFT smoke (RoboDojo real manifest / RealRobot synthetic).
set -Eeuo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd -- "$HERE/../.." && pwd)
WALLWM_ROOT="${WALLWM_ROOT:-$(cd -- "$REPO/.." && pwd)}"
case "${1:-}" in
  robodojo)   NAME=robodojo ;;
  realrobot|RealRobot) NAME=realrobot ;;
  *) echo "Usage: $0 <robodojo|realrobot>" >&2; exit 2 ;;
esac
shift || true

export PYTHON="${PYTHON:-$WALLWM_ROOT/env/vap_v2/bin/python}"
export WALLX_MODEL_ROOT="${WALLX_MODEL_ROOT:-$WALLWM_ROOT/models/vap_ckpts}"
export VAP_TEXT_FEATURE_CACHE_PATH="${VAP_TEXT_FEATURE_CACHE_PATH:-$WALLWM_ROOT/data/robodojo/qwen35_9b_robodojo_official_v3_text_head_20261003.pt}"
export VAP_OUTPUT="${VAP_OUTPUT:-$WALLWM_ROOT/smoke_runs/${NAME}_$(date +%Y%m%d_%H%M%S)}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
export NNODES=1 NODE_RANK=0
export WALLX_EXPECT_WORLD_SIZE="${WALLX_EXPECT_WORLD_SIZE:-$NPROC_PER_NODE}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset WANDB_API_KEY WANDB_MODE WANDB_RUN_ID WANDB_RESUME || true
mkdir -p "$VAP_OUTPUT"

if [[ "$NAME" == robodojo ]]; then
  export VAP_DATA_CONFIG="${VAP_DATA_CONFIG:-$WALLWM_ROOT/data/robodojo/manifests/robodojo_train_data.yml}"
  export VAP_ACTION_STATS="${VAP_ACTION_STATS:-$WALLWM_ROOT/data/robodojo/normalizer_keys_robodojo_ee_v3_full_master_relative_global.json}"
  export X2ROBOT_DATASET_V2_ROOT="${X2ROBOT_DATASET_V2_ROOT:-$REPO/third_party/x2robot_dataset_v2}"
  export PYTHONPATH="$REPO:$X2ROBOT_DATASET_V2_ROOT:$REPO/third_party/dmuon:$REPO/third_party/harrix/python:$REPO/third_party/x2robot_utils/python"
  echo "smoke=$NAME(real-manifest) config=configs/models/vap/sft_smoke_robodojo.yaml world=$WALLX_EXPECT_WORLD_SIZE output=$VAP_OUTPUT"
  cd "$REPO"
  exec "$PYTHON" -m torch.distributed.run --nproc_per_node="$NPROC_PER_NODE" \
    --nnodes=1 --node_rank=0 --rdzv_backend=static \
    --master_addr="${MASTER_ADDR:-127.0.0.1}" --master_port="${MASTER_PORT:-29500}" \
    --rdzv_id=wall_wm_2_0_training \
    "$REPO/scripts/vap/real_robodojo_bridge.py" --config configs/models/vap/sft_smoke_robodojo.yaml "$@"
else
  export VAP_ACTION_STATS="${VAP_ACTION_STATS:-$REPO/workspace/example/vap/config/synthetic_action_stats.json}"
  export X2ROBOT_DATASET_ROOT="${X2ROBOT_DATASET_ROOT:-$REPO/third_party/x2robot_dataset_v2}"
  echo "smoke=$NAME(synthetic) config=configs/models/vap/sft_smoke_realrobot.yaml world=$WALLX_EXPECT_WORLD_SIZE output=$VAP_OUTPUT"
  exec bash "$REPO/scripts/train.sh" configs/models/vap/sft_smoke_realrobot.yaml "$@"
fi
