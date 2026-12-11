#!/usr/bin/env bash
# Stage 2: Evidence-Aware Rejection-Sampling Fine-Tuning (RFT) for PVKT
# Trains on rubric-filtered self-sampled trajectories (K=16) mixed with original SFT replay.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-9B}"
SFT_ADAPTER="${SFT_ADAPTER:-outputs/pvkt_sft_9b/best_checkpoint}"
RFT_TRAIN_JSONL="${RFT_TRAIN_JSONL:-outputs/pvkt_rft_selected/rft_mixed_train.jsonl}"
RFT_VAL_JSONL="${RFT_VAL_JSONL:-outputs/pvkt_rft_selected/rft_mixed_valid.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/pvkt_rft_9b}"
SEED="${SEED:-42}"

swift sft \
  --model "${MODEL_PATH}" \
  --adapters "${SFT_ADAPTER}" \
  --dataset "${RFT_TRAIN_JSONL}" \
  --val_dataset "${RFT_VAL_JSONL}" \
  --output_dir "${OUTPUT_DIR}" \
  --tuner_type lora \
  --target_modules all-linear \
  --freeze_vit true \
  --freeze_aligner false \
  --lora_rank 16 \
  --lora_alpha 32 \
  --learning_rate 2e-6 \
  --bf16 true \
  --gradient_checkpointing true \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --max_steps 40 \
  --max_length 4096 \
  --max_pixels 262144 \
  --warmup_ratio 0.03 \
  --eval_strategy steps \
  --eval_steps 10 \
  --save_strategy steps \
  --save_steps 10 \
  --seed "${SEED}" \
  --data_seed "${SEED}" \
  --report_to none
