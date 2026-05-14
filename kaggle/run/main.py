import os
import subprocess
import sys
from datetime import datetime, timezone
from time import perf_counter
from kaggle_secrets import UserSecretsClient


def log(message):
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"[{timestamp}] {message}", flush=True)


def run_cmd(cmd):
    start = perf_counter()
    log(f"Executing: {cmd}")
    result = subprocess.run(cmd, shell=True, check=True)
    log(f"Command finished in {perf_counter() - start:.1f}s")
    return result


total_start = perf_counter()

# 1. Install Dependencies
log("Installing dependencies")
run_cmd('pip uninstall -y -q torchvision torchaudio')
run_cmd('pip install -q -U "torch==2.6.0" "accelerate>=0.34.0" "datasets>=2.20.0" "huggingface_hub>=0.24.0" "onnx>=1.16.0" "onnxruntime>=1.18.0" "onnxruntime-tools>=1.7.0" "optimum[onnxruntime]>=1.21.0" "transformers>=4.44.0" "wandb>=0.17.0"')
run_cmd('python -c "import sys, torch; print(f\'Python: {sys.version}\'); print(f\'Torch: {torch.__version__}\'); print(f\'CUDA available: {torch.cuda.is_available()}\'); print(f\'CUDA version: {torch.version.cuda}\'); print(f\'GPU count: {torch.cuda.device_count()}\'); [print(f\'GPU {i}: {torch.cuda.get_device_name(i)} capability={torch.cuda.get_device_capability(i)}\') for i in range(torch.cuda.device_count())]"')

# 2. Setup W&B (if secret exists)
wandb_enabled = False
try:
    user_secrets = UserSecretsClient()
    wandb_key = user_secrets.get_secret("WANDB_API_KEY")
    os.environ["WANDB_API_KEY"] = wandb_key
    log("W&B API Key found and configured")
    wandb_enabled = True
except Exception as e:
    log(f"W&B API Key not found or error occurred: {e}. Skipping W&B")

# 3. Run Training Script
log("Starting training script")
# The script is now provided via a Kaggle Dataset
script_path = "/kaggle/input/slop-marker-scripts/train_export_minilm.py"
train_cmd = (
    f'python {script_path} '
    '--output-dir /kaggle/working/outputs/minilm-ai-detector '
    '--epochs 1 '
    '--batch-size 32 '
    '--max-length 256 '
    '--max-train-rows 12000 '
    '--max-validation-rows 3000'
)
if wandb_enabled:
    train_cmd += ' --wandb-project slop-marker --wandb-run-name minilm-defactify-kaggle'
run_cmd(train_cmd)

# 4. Package for Extension
log("Packaging model zip for extension")
run_cmd('cd /kaggle/working/outputs/minilm-ai-detector/extension-model && zip -r /kaggle/working/minilm-ai-detector-extension-model.zip .')

log(f"Training and packaging complete in {perf_counter() - total_start:.1f}s")
