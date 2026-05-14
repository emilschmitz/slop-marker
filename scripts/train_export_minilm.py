#!/usr/bin/env python3
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
import shutil
from time import perf_counter
from pathlib import Path

import numpy as np
from datasets import DatasetDict, load_dataset
from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


def log(message):
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"[{timestamp}] {message}", flush=True)


def format_duration(start):
    return f"{perf_counter() - start:.1f}s"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune MiniLM for human-vs-AI sequence classification and export INT8 ONNX."
    )
    parser.add_argument(
        "--dataset-name",
        default="Rajarshi-Roy-research/Defactify_Text_Dataset",
        help="Hugging Face dataset repo.",
    )
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--text-column", default="Text")
    parser.add_argument("--label-column", default="Label_A")
    parser.add_argument("--ai-label", default=None, help="Optional raw label value that should map to class 1")
    parser.add_argument("--model-name", default="microsoft/MiniLM-L12-H384-uncased")
    parser.add_argument("--output-dir", default="outputs/minilm-ai-detector")
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-validation-rows", type=int, default=None)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--eval-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb-project", default=None, help="Enable W&B logging with this project name.")
    parser.add_argument("--wandb-entity", default=None, help="Optional W&B team/user entity.")
    parser.add_argument("--wandb-run-name", default=None, help="Optional W&B run name.")
    return parser.parse_args()


def normalize_label(value, ai_label=None):
    if isinstance(value, (int, np.integer)):
        return int(value)

    normalized = str(value).strip().lower()
    if ai_label is not None and normalized == str(ai_label).strip().lower():
        return 1
    if normalized in {"ai", "machine", "generated", "synthetic", "gpt", "llm", "1", "true"}:
        return 1
    if normalized in {"human", "real", "organic", "0", "false"}:
        return 0

    raise ValueError(f"Cannot map label {value!r}; pass --ai-label or pre-normalize the dataset.")


def prepare_dataset(args, tokenizer):
    start = perf_counter()
    log(f"Loading dataset {args.dataset_name!r} config={args.dataset_config!r}")
    raw = load_dataset(args.dataset_name, args.dataset_config)
    if not isinstance(raw, DatasetDict):
        raw = DatasetDict({"train": raw})
    log(f"Loaded splits: {', '.join(f'{name}={len(split)}' for name, split in raw.items())}")
    log(f"Train columns: {raw['train'].column_names}")

    if "validation" not in raw and "test" not in raw:
        log(f"Creating validation split with eval_size={args.eval_size} seed={args.seed}")
        split = raw["train"].train_test_split(test_size=args.eval_size, seed=args.seed, stratify_by_column=args.label_column)
        raw = DatasetDict({"train": split["train"], "validation": split["test"]})
    elif "validation" not in raw and "test" in raw:
        log("Using test split as validation split")
        raw["validation"] = raw["test"]

    required = {args.text_column, args.label_column}
    missing = required.difference(raw["train"].column_names)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)} in dataset. Available: {raw['train'].column_names}")

    limits = {"train": args.max_train_rows, "validation": args.max_validation_rows}
    for split_name, limit in limits.items():
        if limit is not None and split_name in raw and len(raw[split_name]) > limit:
            log(f"Limiting {split_name} split from {len(raw[split_name])} to {limit} rows with seed={args.seed}")
            raw[split_name] = raw[split_name].shuffle(seed=args.seed).select(range(limit))

    def convert(batch):
        labels = [normalize_label(value, args.ai_label) for value in batch[args.label_column]]
        texts = ["" if value is None else str(value) for value in batch[args.text_column]]
        tokenized = tokenizer(texts, truncation=True, max_length=args.max_length)
        tokenized["labels"] = labels
        return tokenized

    keep = {args.text_column, args.label_column}
    remove_columns = [column for column in raw["train"].column_names if column not in keep]
    log(f"Tokenizing text_column={args.text_column!r} label_column={args.label_column!r} max_length={args.max_length}")
    tokenized = raw.map(convert, batched=True, remove_columns=remove_columns, desc="Tokenizing dataset")
    for split_name, split in tokenized.items():
        label_counts = Counter(split["labels"])
        log(f"Prepared split {split_name}: rows={len(split)} labels={dict(sorted(label_counts.items()))}")
    log(f"Dataset preparation complete in {format_duration(start)}")
    return tokenized


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    labels = np.asarray(labels)
    accuracy = float(np.mean(predictions == labels))
    true_positives = int(np.sum((predictions == 1) & (labels == 1)))
    false_positives = int(np.sum((predictions == 1) & (labels == 0)))
    false_negatives = int(np.sum((predictions == 0) & (labels == 1)))
    precision = true_positives / (true_positives + false_positives) if true_positives + false_positives else 0.0
    recall = true_positives / (true_positives + false_negatives) if true_positives + false_negatives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def write_label_config(model_dir):
    config_path = Path(model_dir) / "config.json"
    config = json.loads(config_path.read_text())
    config["id2label"] = {"0": "HUMAN", "1": "AI"}
    config["label2id"] = {"HUMAN": 0, "AI": 1}
    config_path.write_text(json.dumps(config, indent=2) + "\n")


def package_transformersjs_model(source_dir, packaged_dir):
    source_dir = Path(source_dir)
    packaged_dir = Path(packaged_dir)
    onnx_dir = packaged_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    for path in source_dir.iterdir():
        if path.is_file() and path.suffix != ".onnx":
            shutil.copy2(path, packaged_dir / path.name)

    onnx_files = list(source_dir.glob("*.onnx")) + list((source_dir / "onnx").glob("*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(f"No ONNX files found in {source_dir}")

    quantized_model = next((path for path in onnx_files if "quantized" in path.name), onnx_files[0])
    log(f"Packaging ONNX model {quantized_model} into {onnx_dir / 'model_quantized.onnx'}")
    shutil.copy2(quantized_model, onnx_dir / "model_quantized.onnx")
    write_label_config(packaged_dir)


def main():
    total_start = perf_counter()
    args = parse_args()
    log(f"Starting MiniLM training/export with args: {vars(args)}")
    report_to = ["wandb"] if args.wandb_project else "none"
    if args.wandb_project:
        os.environ["WANDB_PROJECT"] = args.wandb_project
        if args.wandb_entity:
            os.environ["WANDB_ENTITY"] = args.wandb_entity
        if args.wandb_run_name:
            os.environ["WANDB_NAME"] = args.wandb_run_name

    output_dir = Path(args.output_dir)
    model_dir = output_dir / "pytorch"
    onnx_dir = output_dir / "onnx"
    quantized_dir = output_dir / "quantized"
    packaged_dir = output_dir / "extension-model"

    log(f"Output directory: {output_dir}")
    log(f"Loading tokenizer {args.model_name!r}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    dataset = prepare_dataset(args, tokenizer)

    log(f"Loading base model {args.model_name!r}")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        id2label={0: "HUMAN", 1: "AI"},
        label2id={"HUMAN": 0, "AI": 1},
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        report_to=report_to,
        run_name=args.wandb_run_name,
        seed=args.seed,
        logging_strategy="steps",
        logging_steps=25,
        logging_first_step=True,
        disable_tqdm=False,
    )
    log(
        "Training configuration: "
        f"epochs={args.epochs} batch_size={args.batch_size} lr={args.learning_rate} "
        f"train_rows={len(dataset['train'])} validation_rows={len(dataset['validation'])}"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    log("Training started")
    train_start = perf_counter()
    train_result = trainer.train()
    log(f"Training finished in {format_duration(train_start)} metrics={train_result.metrics}")

    log("Evaluation started")
    eval_start = perf_counter()
    eval_metrics = trainer.evaluate()
    log(f"Evaluation finished in {format_duration(eval_start)} metrics={eval_metrics}")

    log(f"Saving PyTorch model to {model_dir}")
    trainer.save_model(model_dir)
    tokenizer.save_pretrained(model_dir)
    write_label_config(model_dir)

    log(f"Exporting ONNX model to {onnx_dir}")
    export_start = perf_counter()
    ort_model = ORTModelForSequenceClassification.from_pretrained(model_dir, export=True)
    ort_model.save_pretrained(onnx_dir)
    tokenizer.save_pretrained(onnx_dir)
    write_label_config(onnx_dir)
    log(f"ONNX export finished in {format_duration(export_start)}")

    log(f"Quantizing ONNX model to {quantized_dir}")
    quantize_start = perf_counter()
    quantizer = ORTQuantizer.from_pretrained(onnx_dir)
    quantization_config = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=False)
    quantizer.quantize(save_dir=quantized_dir, quantization_config=quantization_config)
    tokenizer.save_pretrained(quantized_dir)
    write_label_config(quantized_dir)
    log(f"Quantization finished in {format_duration(quantize_start)}")

    log(f"Packaging extension model to {packaged_dir}")
    package_transformersjs_model(quantized_dir, packaged_dir)

    log(f"Quantized ONNX model written to: {quantized_dir}")
    log(f"Extension-ready model written to: {packaged_dir}")
    log(f"Training/export complete in {format_duration(total_start)}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
