#!/bin/bash
set -e

# Usage:
#   bash run.sh eval [CKPT]                 # Evaluate checkpoint (default: ../logs_final/ckpts/best_val_unseen)
#   bash run.sh train_stage1                # Stage 1: train base VLN model without flow matching query
#   bash run.sh train_stage2 [STAGE1_CKPT]  # Stage 2: load Stage-1 checkpoint and train flow_matching_query only

MODE="${1:-eval}"
GPU_ID="${GPU_ID:-0}"
EVAL_SPLITS="${EVAL_SPLITS:-val_seen,val_unseen,t_unseen}"

DATASET_DIR="${DATASET_DIR:-../../datasets}"
EUPE_REPO_DIR="../third_party/EUPE"
EUPE_WEIGHTS_PATH="../third_party/pretrained_weights/EUPE-ViT-B.pt"
FINAL_CKPT="../logs_final/ckpts/best_val_unseen"
DEFAULT_STAGE1_CKPT="./logs_stage1/ckpts/best_val_unseen"

COMMON_ARGS="
  --root_dir ${DATASET_DIR}
  --REPO_DIR ${EUPE_REPO_DIR}
  --weights_DIR ${EUPE_WEIGHTS_PATH}
  --device_id 0
  --seed 0
"

if [ "${MODE}" = "eval" ]; then
    CKPT="${2:-${FINAL_CKPT}}"
    CUDA_VISIBLE_DEVICES=${GPU_ID} python main.py \
        --output_dir ./logs_eval \
        --resume_file "${CKPT}" \
        --use_flow_query True \
        --eval_splits "${EVAL_SPLITS}" \
        --inference \
        ${COMMON_ARGS}
elif [ "${MODE}" = "train_stage1" ]; then
    CUDA_VISIBLE_DEVICES=${GPU_ID} python main.py \
        --output_dir ./logs_stage1 \
        --use_flow_query False \
        ${COMMON_ARGS}
elif [ "${MODE}" = "train_stage2" ]; then
    STAGE1_CKPT="${2:-${DEFAULT_STAGE1_CKPT}}"
    CUDA_VISIBLE_DEVICES=${GPU_ID} python main.py \
        --output_dir ./logs_stage2 \
        --resume_file "${STAGE1_CKPT}" \
        --use_flow_query True \
        ${COMMON_ARGS}
else
    echo "Unknown mode: ${MODE}. Use 'eval', 'train_stage1', or 'train_stage2'."
    exit 1
fi
