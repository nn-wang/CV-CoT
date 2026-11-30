#!/usr/bin/env bash
set -euo pipefail

export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

FG_MODEL="${FG_MODEL:-models/waterbird-7b-fg}"
BG_MODEL="${BG_MODEL:-models/waterbird-7b-bg}"
FBCD_MODEL="${FBCD_MODEL:-models/waterbird-7b-fg}"
POLICY_CKPT="${POLICY_CKPT:-models/waterbird-7b-adaptive-alpha-policy/best.pt}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2}" \
python src/cv-cot.py \
  --exp-name "${EXP_NAME:-waterbird-7b-cvcot-adaptive-alpha}" \
  --task waterbird \
  --fg-model-path "$FG_MODEL" \
  --bg-model-path "$BG_MODEL" \
  --vcd-model-path "$FBCD_MODEL" \
  --policy-checkpoint "$POLICY_CKPT" \
  --policy-device "${POLICY_DEVICE:-cuda:2}" \
  --fg-device "${FG_DEVICE:-0}" \
  --bg-device "${BG_DEVICE:-1}" \
  --fbcd-device "${FBCD_DEVICE:-cuda:2}" \
  --batch-size "${BATCH_SIZE:-1}" \
  --beta "${BETA:-0.1}" \
  --dtype "${DTYPE:-bfloat16}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.95}"
