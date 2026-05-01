"""LoRA r=2 comparison on GLUE tasks.

Runs LoRA with r=2 on DeBERTa-v3-base for parameter-matched comparison
with QuIC adapters. Uses same training infrastructure as train_glue.py.

Usage:
    python3 train_lora_baseline.py --task mrpc --seed 42 --lora_r 2
    python3 train_lora_baseline.py --task mrpc --seed 42 --lora_r 8  # standard LoRA baseline
"""

import os
import sys
import argparse
import json
import torch
import numpy as np
import random
from datetime import datetime

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)
from datasets import load_dataset
from peft import get_peft_model, LoraConfig, TaskType
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from scipy.stats import pearsonr, spearmanr


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def compute_metrics(eval_pred, task):
    predictions, labels = eval_pred
    if task != "stsb":
        predictions = np.argmax(predictions, axis=1)

    if task == "cola":
        return {"matthews_correlation": matthews_corrcoef(labels, predictions)}
    elif task == "stsb":
        return {
            "pearson": pearsonr(labels, predictions)[0],
            "spearmanr": spearmanr(labels, predictions)[0],
            "combined_score": (pearsonr(labels, predictions)[0] + spearmanr(labels, predictions)[0]) / 2,
        }
    elif task in ["mrpc", "qqp"]:
        return {
            "accuracy": accuracy_score(labels, predictions),
            "f1": f1_score(labels, predictions),
        }
    else:
        return {"accuracy": accuracy_score(labels, predictions)}


def tokenize_function(examples, tokenizer, task, max_length):
    if task in ["rte", "mrpc", "stsb"]:
        result = tokenizer(
            examples["sentence1"], examples["sentence2"],
            padding="max_length", truncation=True, max_length=max_length,
        )
    elif task in ["sst2", "cola"]:
        result = tokenizer(
            examples["sentence"],
            padding="max_length", truncation=True, max_length=max_length,
        )
    else:
        raise ValueError(f"Unsupported task: {task}")

    if "label" in examples:
        result["labels"] = examples["label"]
    return result


# Best hyperparameters from QuIC HPO (same training recipe, different adapter)
TASK_HPARAMS = {
    "sst2": {"lr": 2e-4, "epochs": 10, "bs": 32, "wd": 0.08, "max_len": 128, "num_labels": 2},
    "cola": {"lr": 1.5e-4, "epochs": 21, "bs": 32, "wd": 0.04, "max_len": 64, "num_labels": 2},
    "rte":  {"lr": 3.6e-4, "epochs": 69, "bs": 32, "wd": 0.07, "max_len": 320, "num_labels": 2},
    "mrpc": {"lr": 6.7e-4, "epochs": 32, "bs": 32, "wd": 0.07, "max_len": 320, "num_labels": 2},
    "stsb": {"lr": 1.2e-3, "epochs": 37, "bs": 32, "wd": 0.07, "max_len": 128, "num_labels": 1},
}

METRIC_KEYS = {
    "sst2": "eval_accuracy",
    "cola": "eval_matthews_correlation",
    "rte": "eval_accuracy",
    "mrpc": "eval_accuracy",
    "stsb": "eval_combined_score",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=TASK_HPARAMS.keys())
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora_r", type=int, default=2)
    parser.add_argument("--model_name", default="microsoft/deberta-v3-base")
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = f"results/lora_r{args.lora_r}_{args.task}_s{args.seed}"

    set_seed(args.seed)
    hp = TASK_HPARAMS[args.task]

    print(f"=== LoRA r={args.lora_r} on {args.task} (seed={args.seed}) ===")

    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=hp["num_labels"]
    )

    # Apply LoRA
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,  # standard alpha = 2r
        target_modules=["query_proj", "key_proj", "value_proj"],
        lora_dropout=0.1,
        task_type=TaskType.SEQ_CLS,
    )
    model = get_peft_model(model, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.4f}%)")

    # Load and tokenize dataset
    dataset = load_dataset("glue", args.task)
    tokenized = dataset.map(
        lambda x: tokenize_function(x, tokenizer, args.task, hp["max_len"]),
        batched=True, remove_columns=dataset["train"].column_names
    )

    # Training args
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=hp["epochs"],
        per_device_train_batch_size=hp["bs"],
        per_device_eval_batch_size=64,
        learning_rate=hp["lr"],
        weight_decay=hp["wd"],
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=METRIC_KEYS[args.task].replace("eval_", ""),
        greater_is_better=True,
        seed=args.seed,
        fp16=True,
        warmup_ratio=0.06,
        lr_scheduler_type="cosine",
        logging_steps=50,
        report_to="none",
        save_total_limit=1,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=lambda p: compute_metrics(p, args.task),
    )

    # Train and evaluate
    trainer.train()
    results = trainer.evaluate()

    metric_key = METRIC_KEYS[args.task]
    score = results.get(metric_key, 0) * 100  # convert to percentage

    print(f"\n=== Results ===")
    print(f"Task: {args.task}")
    print(f"LoRA r={args.lora_r}")
    print(f"Seed: {args.seed}")
    print(f"Trainable params: {trainable:,}")
    print(f"Score: {score:.2f}%")

    # Save results
    result_dict = {
        "task": args.task,
        "adapter": f"lora_r{args.lora_r}",
        "seed": args.seed,
        "trainable_params": trainable,
        "score": score,
        "metric": metric_key,
        "all_metrics": {k: v for k, v in results.items()},
        "timestamp": datetime.now().isoformat(),
    }

    os.makedirs("results", exist_ok=True)
    out_file = f"results/lora_r{args.lora_r}_{args.task}_s{args.seed}.json"
    with open(out_file, "w") as f:
        json.dump(result_dict, f, indent=2)
    print(f"Saved to {out_file}")


if __name__ == "__main__":
    main()
