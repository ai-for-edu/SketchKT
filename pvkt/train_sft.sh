#!/usr/bin/env bash
# Stage 1: Supervised Fine-Tuning (SFT) for Progress-Verified KT (PVKT)
# Requires ms-swift (https://github.com/modelscope/ms-swift)
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-9B}"
TRAIN_JSONL="${TRAIN_JSONL:-data/pvkt/sft_train.jsonl}"
VAL_JSONL="${VAL_JSONL:-data/pvkt/sft_valid.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/pvkt_sft_9b}"
SEED="${SEED:-42}"

swift sft \
  --model "${MODEL_PATH}" \
  --dataset "${TRAIN_JSONL}" \
  --val_dataset "${VAL_JSONL}" \
  --output_dir "${OUTPUT_DIR}" \
  --tuner_type lora \
  --target_modules all-linear \
  --freeze_vit true \
  --freeze_aligner false \
  --lora_rank 16 \
  --lora_alpha 32 \
  --learning_rate 1e-4 \
  --bf16 true \
  --gradient_checkpointing true \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --num_train_epochs 3 \
  --max_length 4096 \
  --max_pixels 262144 \
  --warmup_ratio 0.03 \
  --eval_strategy epoch \
  --save_strategy epoch \
  --load_best_model_at_end true \
  --metric_for_best_model loss \
  --greater_is_better false \
  --seed "${SEED}" \
  --data_seed "${SEED}" \
  --report_to none
