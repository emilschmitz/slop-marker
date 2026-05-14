# Kaggle Training Runbook

Use this when you want to train the MiniLM detector in a Kaggle Notebook instead
of provisioning a Lambda Cloud instance.

## Repository Layout

```text
kaggle/
  run/               # Kaggle script kernel submitted with `kaggle kernels push`
  script-dataset/    # Kaggle dataset containing train_export_minilm.py
  output/            # Downloaded logs/artifacts from kernel runs
  monitor.sh         # Polls the current remote kernel
  last_status.txt    # Last observed Kaggle status
```

## CLI Run

Publish the training script dataset:

```bash
kaggle datasets version -p kaggle/script-dataset \
  -m "Update training script"
```

Submit the kernel:

```bash
kaggle kernels push -p kaggle/run
```

Monitor:

```bash
kaggle/monitor.sh
```

## Notebook Settings

Create a Kaggle Notebook and set:

- Accelerator: `GPU T4 x2` if available, otherwise `GPU P100`
- Internet: `On`
- Persistence: default is fine

## Cell 1: Install Dependencies

```python
!pip install -q -U \
  "accelerate>=0.34.0" \
  "datasets>=2.20.0" \
  "huggingface_hub>=0.24.0" \
  "onnx>=1.16.0" \
  "onnxruntime>=1.18.0" \
  "onnxruntime-tools>=1.7.0" \
  "optimum[onnxruntime]>=1.21.0" \
  "torch==2.6.0" \
  "transformers>=4.44.0" \
  "wandb>=0.17.0"
```

Restart the notebook kernel if Kaggle prompts you to.

## Cell 2: Optional W&B Login

If you want Weights & Biases tracking, add a Kaggle secret named `WANDB_API_KEY`
and run:

```python
from kaggle_secrets import UserSecretsClient
import os

os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
!wandb login $WANDB_API_KEY
```

Skip this cell if you do not want W&B logging.

## Cell 3: Upload Training Script

Upload `scripts/train_export_minilm.py` into the notebook, or use the copy in
`kaggle/script-dataset/train_export_minilm.py`, then run:

```python
!ls -lah /kaggle/working
```

If the upload lands somewhere else, copy it into `/kaggle/working`.

## Cell 4: Train and Export

```python
!python /kaggle/working/train_export_minilm.py \
  --output-dir /kaggle/working/outputs/minilm-ai-detector \
  --epochs 3 \
  --batch-size 16 \
  --max-length 384
```

For faster experiment-loop runs, cap the dataset and use one epoch:

```python
!python /kaggle/working/train_export_minilm.py \
  --output-dir /kaggle/working/outputs/minilm-ai-detector \
  --epochs 1 \
  --batch-size 32 \
  --max-length 256 \
  --max-train-rows 12000 \
  --max-validation-rows 3000
```

To log to W&B, add:

```text
  --wandb-project slop-marker \
  --wandb-run-name minilm-defactify-kaggle
```

The script defaults to:

- dataset: `Rajarshi-Roy-research/Defactify_Text_Dataset`
- text column: `Text`
- label column: `Label_A`

## Cell 5: Zip the Extension Model

```python
!cd /kaggle/working/outputs/minilm-ai-detector/extension-model && \
  zip -r /kaggle/working/minilm-ai-detector-extension-model.zip .
```

Download `minilm-ai-detector-extension-model.zip` from the Kaggle output panel.

## Local Install

Unzip the contents into:

```text
public/assets/models/minilm-ai-detector/
```

Then rebuild locally:

```bash
bun run build
```
