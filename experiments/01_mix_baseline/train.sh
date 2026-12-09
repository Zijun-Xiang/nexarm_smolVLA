#!/usr/bin/env bash
# Experiment 01: continue the first NexArm fine-tune on the merged 100 episodes.
# Only the action expert trains (vision encoder and language model frozen). State = 6 joints.
# Result: fits the training data, misses the grasp on the real arm (see README.md).
here=$(cd "$(dirname "$0")" && pwd)
script=$here/train_vast.sh; [[ -f $script ]] || script=$here/../../scripts/train_vast.sh
NAME=smolvla_nexarm_stack_mix \
DATASET=zijunxiang/nexarm_stack_mix \
BASE=zijunxiang/smolvla_nexarm_stack \
STEPS=20000 BATCH=64 \
bash "$script" "$@"
