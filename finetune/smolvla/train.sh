#!/usr/bin/env bash
# Fine-tune SmolVLA on the MoveBench demonstrations with LeRobot (0.5.2).
#
#   bash finetune/smolvla/train.sh DATASET_DIR [OUTPUT_DIR]
#
# DATASET_DIR is a local copy of https://huggingface.co/datasets/yanyanzhang/MoveBench.
# The dataset is released in the LeRobot v2.1 format. The first command
# converts it in place to the v3.0 format that this LeRobot version reads
# (the original copy is kept next to it as DATASET_DIR_old).
# LeRobot is installed with the extras "smolvla" and "training".
set -euo pipefail

DATASET_DIR=${1:?path of the MoveBench dataset}
OUTPUT_DIR=${2:-outputs/train/smolvla_movebench}

python -m lerobot.scripts.convert_dataset_v21_to_v30 \
    --repo-id=yanyanzhang/MoveBench \
    --root="$DATASET_DIR" \
    --push-to-hub=false

# The base model names its cameras camera1 and camera2. SmolVLA does not
# normalize images with dataset statistics, and the dataset has none.
lerobot-train \
    --policy.path=lerobot/smolvla_base \
    --policy.push_to_hub=false \
    --policy.freeze_vision_encoder=false \
    --policy.train_expert_only=false \
    --rename_map='{"observation.images.base_camera": "observation.images.camera1", "observation.images.hand_camera": "observation.images.camera2"}' \
    --dataset.repo_id=yanyanzhang/MoveBench \
    --dataset.root="$DATASET_DIR" \
    --dataset.use_imagenet_stats=false \
    --batch_size=64 \
    --steps=20000 \
    --policy.scheduler_decay_steps=20000 \
    --save_freq=5000 \
    --output_dir="$OUTPUT_DIR" \
    --job_name=smolvla_movebench \
    --policy.device=cuda \
    --wandb.enable=false
