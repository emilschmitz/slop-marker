# Kaggle Training Runbook

Use this when you want to train the MiniLM detector in a Kaggle Notebook instead
of provisioning a Lambda Cloud instance.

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
  "evaluate>=0.4.2" \
  "huggingface_hub>=0.24.0" \
  "numpy>=1.26.0" \
  "onnx>=1.16.0" \
  "onnxruntime>=1.18.0" \
  "onnxruntime-tools>=1.7.0" \
  "optimum[onnxruntime]>=1.21.0" \
  "scikit-learn>=1.5.0" \
  "torch>=2.4.0" \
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

Upload `scripts/train_export_minilm.py` into the notebook, then run:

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
