#!/usr/bin/env bash
# Reconstruct the training recipe without the cluster-specific logging wrapper.
set -euo pipefail
: "${DS_ROOT:?Set DS_ROOT to the merged LeRobot data directory}"
: "${PI05_BASE:?Set PI05_BASE to a local pi05 base checkpoint}"
: "${OUT:?Set OUT to a new output directory}"
STEPS=${STEPS:-20000}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
exec lerobot-train \
  --dataset.repo_id=local/so101_cotrain_v1 \
  --dataset.root="$DS_ROOT" \
  --policy.type=pi05 \
  --policy.pretrained_path="$PI05_BASE" \
  --policy.dtype=float32 \
  --accelerator.mixed_precision=bf16 \
  --policy.freeze_vision_encoder=true \
  --policy.gradient_checkpointing=true \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --policy.scheduler_decay_steps=$STEPS \
  --rename_map='{"observation.images.top":"observation.images.base_0_rgb","observation.images.wrist":"observation.images.left_wrist_0_rgb"}' \
  --batch_size=32 \
  --num_workers=8 \
  --steps=$STEPS \
  --save_freq=5000 \
  --log_freq=100 \
  --wandb.enable=false \
  --output_dir="$OUT" \
  --job_name=so101_pi05_cotrain \
  "$@"
