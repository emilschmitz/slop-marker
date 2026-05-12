#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <ssh-target> [huggingface-dataset-name] [extra train_export_minilm.py args...]" >&2
  exit 2
fi

SSH_TARGET="$1"
DATASET_NAME="${2:-Rajarshi-Roy-research/Defactify_Text_Dataset}"
if [[ $# -ge 2 ]]; then
  shift 2
else
  shift 1
fi

REMOTE_DIR="${REMOTE_DIR:-~/slop-marker-training}"
LOCAL_MODEL_DIR="${LOCAL_MODEL_DIR:-public/assets/models/minilm-ai-detector}"

ssh "$SSH_TARGET" "mkdir -p $REMOTE_DIR"
scp requirements-training.txt scripts/train_export_minilm.py "$SSH_TARGET:$REMOTE_DIR/"
ssh "$SSH_TARGET" "cd $REMOTE_DIR && python3 -m venv .venv && . .venv/bin/activate && pip install -U pip && pip install -r requirements-training.txt"
ssh "$SSH_TARGET" "cd $REMOTE_DIR && . .venv/bin/activate && python train_export_minilm.py --dataset-name '$DATASET_NAME' $*"

mkdir -p "$LOCAL_MODEL_DIR"
rsync -av --delete "$SSH_TARGET:$REMOTE_DIR/outputs/minilm-ai-detector/extension-model/" "$LOCAL_MODEL_DIR/"

echo "Downloaded quantized model to $LOCAL_MODEL_DIR"
