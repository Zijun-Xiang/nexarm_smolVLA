#!/usr/bin/env bash
# Experiment 02: cross-embodiment transfer from lerobot/smolvla_base again, on the same 100
# episodes, with the pick and place positions in the state (11 numbers, see add_targets.py),
# the whole model trained (vision encoder and language model too) and image augmentation.
here=$(cd "$(dirname "$0")" && pwd)
script=$here/train_vast.sh; [[ -f $script ]] || script=$here/../../scripts/train_vast.sh
NAME=smolvla_nexarm_stack_mix_xy \
DATASET=zijunxiang/nexarm_stack_mix_xy \
BASE=lerobot/smolvla_base \
STEPS=${STEPS:-20000} BATCH=${BATCH:-32} \
EXTRA="${EXTRA:-} --policy.freeze_vision_encoder=false --policy.train_expert_only=false --policy.optimizer_lr=5e-5 --dataset.image_transforms.enable=true" \
bash "$script" "$@"
