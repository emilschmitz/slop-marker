# Slop Marker

Chrome Manifest V3 extension that locally highlights likely AI-generated text
using a fine-tuned MiniLM sequence classifier through Transformers.js. The
worker uses the current `@huggingface/transformers` runtime for WebGPU support;
`@xenova/transformers` is installed because it was part of the original project
brief, but its pinned ONNX Runtime path is WASM-only.

## Extension

```bash
bun install
bun run build
```

Load `dist/` in Chrome at `chrome://extensions` with Developer Mode enabled.

The extension expects model assets at:

```text
public/assets/models/minilm-ai-detector/
  config.json
  tokenizer.json
  tokenizer_config.json
  special_tokens_map.json
  onnx/model_quantized.onnx
```

The content script:

- walks visible text nodes with `TreeWalker`;
- maps text nodes to global character offsets;
- splits the master string into 400-character chunks with 50-character overlap;
- sends chunks to a WebWorker in batches of 50;
- max-pools overlapping chunk scores over character indices;
- wraps flagged ranges with `<mark>` using red alpha from the model score.

## Training

Install the remote training requirements on a GPU machine:

```bash
pip install -r requirements-training.txt
```

Run:

```bash
python scripts/train_export_minilm.py \
  --dataset-name Rajarshi-Roy-research/Defactify_Text_Dataset
```

The script also creates `outputs/minilm-ai-detector/extension-model/`, which is
the directory layout expected by the Chrome extension.

For Lambda Cloud execution and local download:

```bash
scripts/run_remote_training.sh <ssh-target> <huggingface-dataset-name> \
  --epochs 3
```

If the dataset is private, run `huggingface-cli login` on the remote instance or
export `HF_TOKEN` there before starting training.

For Weights & Biases logging, set `WANDB_API_KEY` in the remote environment and
pass `--wandb-project slop-marker`. You can also pass `--wandb-entity <team>` and
`--wandb-run-name <name>`.

Do not commit W&B credentials. For local runs, put them in an untracked `.env`
or export them in the shell. For Kaggle, store `WANDB_API_KEY` as a Kaggle
secret.

## Kaggle Training

Kaggle is also supported. See `kaggle/README.md` for a notebook runbook that
trains on Kaggle GPU, exports the quantized ONNX model, and zips the extension
model assets for local install.
