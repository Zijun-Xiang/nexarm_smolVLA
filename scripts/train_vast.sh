#!/usr/bin/env bash
# Fine-tune SmolVLA on a rented GPU (vast.ai, any Linux box with an NVIDIA GPU).
#
#   hf auth login                     # once, paste a Hugging Face token with write access
#   bash train_vast.sh                # starts in the background; safe to close the terminal
#   tail -f /workspace/train.log      # watch it
#
# Running it again after an interruption resumes from the last checkpoint.
# Checkpoints go to /workspace/outputs/<name>, and each one is also pushed to the private Hugging
# Face repo <user>/<name>, so a destroyed instance loses little.
#
# Same recipe as the first fine-tune (docs/PLAN.md stage 8): top camera -> camera1, wrist ->
# camera2, third camera empty. By default it continues from that first fine-tune
# (zijunxiang/smolvla_nexarm_stack, 20000 steps on the human demos); BASE=lerobot/smolvla_base
# starts from the SO-100 pretraining instead. Normalisation uses the new dataset's statistics.
set -euo pipefail
[[ -x /venv/main/bin/python ]] && export PATH=/venv/main/bin:$PATH  # vast.ai images

NAME=${NAME:-smolvla_nexarm_stack_mix}
BASE=${BASE:-zijunxiang/smolvla_nexarm_stack}
DATASET=${DATASET:-zijunxiang/nexarm_stack_mix}
STEPS=${STEPS:-20000}
BATCH=${BATCH:-64}
SAVE_FREQ=${SAVE_FREQ:-5000}
WORKERS=${WORKERS:-8}
# More lerobot-train options, e.g. full fine-tuning with image augmentation:
#   EXTRA="--policy.freeze_vision_encoder=false --policy.train_expert_only=false --policy.optimizer_lr=5e-5 --dataset.image_transforms.enable=true"
EXTRA=${EXTRA:-}
ROOT=${ROOT:-/workspace}
OUT=$ROOT/outputs/$NAME
LOG=$ROOT/train.log

if [[ "${1:-}" != "--foreground" ]]; then
    nohup bash "$0" --foreground >"$LOG" 2>&1 &
    echo "Training started in the background (pid $!). Watch it with:  tail -f $LOG"
    exit 0
fi

echo "== $(date) setting up"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if ! command -v ffmpeg >/dev/null; then
    (apt-get update -qq && apt-get install -y -qq ffmpeg) || sudo apt-get install -y -qq ffmpeg
fi
python -c "import lerobot, sys; assert lerobot.__version__ == '0.7.0'" 2>/dev/null \
    || pip install -q "lerobot[smolvla,training]==0.7.0"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); assert torch.cuda.is_available()"
HF_USER=$(python -c "from huggingface_hub import whoami; print(whoami()['name'])" 2>/dev/null || true)
[[ -n "$HF_USER" ]] || { echo "Not logged in to Hugging Face: run  hf auth login  first."; exit 1; }
echo "Hugging Face user: $HF_USER"

RENAME='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'
if [[ -f "$OUT/checkpoints/last/pretrained_model/train_config.json" ]]; then
    echo "== $(date) resuming $NAME"
    lerobot-train --config_path="$OUT/checkpoints/last/pretrained_model/train_config.json" --resume=true
else
    echo "== $(date) training $NAME from $BASE on $DATASET: $STEPS steps, batch $BATCH"
    lerobot-train \
        --dataset.repo_id="$DATASET" \
        --policy.path="$BASE" \
        --policy.empty_cameras=1 \
        --rename_map="$RENAME" \
        --policy.device=cuda \
        --policy.repo_id="$HF_USER/$NAME" \
        --policy.push_to_hub=true \
        --policy.private=true \
        --output_dir="$OUT" \
        --job_name="$NAME" \
        --steps="$STEPS" \
        --batch_size="$BATCH" \
        --num_workers="$WORKERS" \
        --save_freq="$SAVE_FREQ" \
        --log_freq=100 \
        --save_checkpoint_to_hub=true $EXTRA
fi
echo "== $(date) done. Model: https://huggingface.co/$HF_USER/$NAME"
