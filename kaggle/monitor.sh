#!/bin/bash
cd "$(dirname "$0")"

while true; do
  # Use a temporary file to avoid command substitution in the shell tool if it's sensitive
  kaggle kernels status esedx12/slop-marker-training > last_status.txt
  STATUS=$(cat last_status.txt)
  echo "$(date): $STATUS"
  kaggle kernels logs esedx12/slop-marker-training > output/latest.log || true
  if grep -qi "complete" last_status.txt; then
    echo "Training successful!"
    kaggle kernels output esedx12/slop-marker-training -p output/latest || true
    exit 0
  elif grep -qi "error" last_status.txt || grep -qi "cancel" last_status.txt; then
    echo "Training failed or cancelled."
    kaggle kernels output esedx12/slop-marker-training -p output/latest || true
    exit 1
  fi
  sleep 60
done
