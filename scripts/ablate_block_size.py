#!/usr/bin/env python3
"""
Block-size ablation on MRPC: THE key paper figure.

Runs C1+C2 compound at r = 3, 8, 16, 48, 96 on MRPC.
Also runs PEFT OFTConfig at matching block numbers for comparison.

Shows: at large blocks (small r), compound is uniquely parameter-efficient.
At small blocks (large r), compound converges to OFT with no benefit.

Uses OFT's hyperparams from BOFT paper Table 7 for MRPC:
  batch_size=32, epochs=14, lr=9e-4, dropout=0.1, max_seq_len=320
"""

import os
import sys
import json
import time
import gc
import copy
import random
import tempfile

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "peft", "src"))
from peft import get_peft_model, CompoundConfig, BOFTConfig, TaskType


MODEL_NAME = "microsoft/deberta-v3-base"
TASK = "mrpc"
SEED = 42
# Only square layers — no dimension mismatch issues
TARGET_MODULES = ["query_proj", "key_proj", "value_proj"]

HYPERPARAMS = {
    "per_device_train_batch_size": 32,
    "per_device_eval_batch_size": 64,
    "num_train_epochs": 14,
    "learning_rate": 9e-4,
    "max_seq_length": 320,
    "warmup_ratio": 0.06,
    "weight_decay": 0.01,
    "lr_scheduler_type": "cosine",
}

# Configs to test: varying r (block count) for compound and OFT
R_VALUES = [3, 8, 16, 48, 96]

CONFIGS = []
for r in R_VALUES:
    block_size = 768 // r
    # C1+C2 right-multiply (our current approach)
    CONFIGS.append({
        "name": f"C1C2_r{r}_right",
        "method": "compound",
        "r": r,
        "compound_pattern": ["comp_1", "comp_2"],
        "num_adapters": 1,
        "use_offset_blocks": False,
        "rotation_mode": "right",
        "description": f"C1+C2 right, r={r} (block_size={block_size})",
    })
    # C1+C2 left-multiply (matches OFT direction)
    CONFIGS.append({
        "name": f"C1C2_r{r}_left",
        "method": "compound",
        "r": r,
        "compound_pattern": ["comp_1", "comp_2"],
        "num_adapters": 1,
        "use_offset_blocks": False,
        "rotation_mode": "left",
        "description": f"C1+C2 left, r={r} (block_size={block_size})",
    })
    # OFT baseline (via BOFTConfig m=1) — only if r divides 768
    if 768 % r == 0:
        CONFIGS.append({
            "name": f"OFT_r{r}",
            "method": "boft",
            "r": r,
            "description": f"OFT (m=1), block_num={r} (block_size={block_size})",
        })


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions),
    }


def run_single(config, tokenized_train, tokenized_val, tokenizer, base_model):
    set_seed(SEED)
    model = copy.deepcopy(base_model)

    if config["method"] == "compound":
        peft_config = CompoundConfig(
            r=config["r"],
            compound_pattern=config["compound_pattern"],
            compound_type="comp",
            num_adapters=config["num_adapters"],
            adapter_multiplicative=True,
            use_orthogonal=True,
            use_offset_blocks=config["use_offset_blocks"],
            block_share=False,
            rotation_mode=config["rotation_mode"],
            task_type=TaskType.SEQ_CLS,
            target_modules=TARGET_MODULES,
        )
    elif config["method"] == "boft":
        block_size = 768 // config["r"]
        peft_config = BOFTConfig(
            boft_block_size=block_size,
            boft_n_butterfly_factor=1,
            boft_dropout=0.0,
            task_type=TaskType.SEQ_CLS,
            target_modules=TARGET_MODULES,
        )

    model = get_peft_model(model, peft_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    adapter_params = sum(p.numel() for n, p in model.named_parameters()
                        if p.requires_grad and "classifier" not in n and "pooler" not in n)

    print(f"\n{'='*60}", flush=True)
    print(f"Config: {config['name']} | {config['description']}", flush=True)
    print(f"Adapter params: {adapter_params:,} | Total trainable: {trainable:,}", flush=True)
    print(f"{'='*60}", flush=True)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with tempfile.TemporaryDirectory() as tmp_dir:
        training_args = TrainingArguments(
            output_dir=tmp_dir,
            per_device_train_batch_size=HYPERPARAMS["per_device_train_batch_size"],
            per_device_eval_batch_size=HYPERPARAMS["per_device_eval_batch_size"],
            num_train_epochs=HYPERPARAMS["num_train_epochs"],
            learning_rate=HYPERPARAMS["learning_rate"],
            warmup_ratio=HYPERPARAMS["warmup_ratio"],
            weight_decay=HYPERPARAMS["weight_decay"],
            lr_scheduler_type=HYPERPARAMS["lr_scheduler_type"],
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            greater_is_better=True,
            bf16=False,
            logging_steps=50,
            report_to="none",
            seed=SEED,
            save_total_limit=1,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_val,
            tokenizer=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
            compute_metrics=compute_metrics,
        )

        t0 = time.time()
        trainer.train()
        train_time = time.time() - t0

        eval_result = trainer.evaluate()
        accuracy = eval_result["eval_accuracy"]
        f1 = eval_result["eval_f1"]

    peak_mem = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0

    result = {
        "config": config["name"],
        "method": config["method"],
        "description": config["description"],
        "r": config["r"],
        "block_size": 768 // config["r"],
        "rotation_mode": config.get("rotation_mode", "N/A"),
        "adapter_params": adapter_params,
        "total_trainable": trainable,
        "accuracy": accuracy,
        "f1": f1,
        "train_time_s": train_time,
        "peak_gpu_gb": peak_mem,
    }

    print(f"RESULT: acc={accuracy:.4f} f1={f1:.4f} params={adapter_params:,} time={train_time:.0f}s", flush=True)

    del model, trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def main():
    print("Block-Size Ablation on MRPC", flush=True)
    print(f"Model: {MODEL_NAME}", flush=True)
    print(f"Target modules: {TARGET_MODULES} (square layers only)", flush=True)
    print(f"R values: {R_VALUES}", flush=True)
    print(f"Configs: {len(CONFIGS)} total", flush=True)
    print(flush=True)

    # Load data once
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    dataset = load_dataset("glue", TASK)
    max_len = HYPERPARAMS["max_seq_length"]

    def tokenize_fn(examples):
        result = tokenizer(examples["sentence1"], examples["sentence2"],
                          padding="max_length", truncation=True, max_length=max_len)
        if "label" in examples:
            result["labels"] = examples["label"]
        return result

    tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=dataset["train"].column_names)

    # Load base model once
    base_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    # Load any previously saved incremental results (resume support)
    results_file = os.path.join(os.path.dirname(__file__), "results", "block_size_ablation_mrpc.json")
    os.makedirs(os.path.dirname(results_file), exist_ok=True)

    all_results = []
    completed_names = set()
    if os.path.exists(results_file):
        with open(results_file) as f:
            all_results = json.load(f)
        completed_names = {r["config"] for r in all_results}
        print(f"Resuming: {len(completed_names)} configs already done, skipping them.", flush=True)

    # Run all configs, saving after each one
    for config in CONFIGS:
        if config["name"] in completed_names:
            print(f"SKIP (already done): {config['name']}", flush=True)
            continue
        try:
            result = run_single(config, tokenized["train"], tokenized["validation"],
                              tokenizer, base_model)
            all_results.append(result)
        except Exception as e:
            print(f"ERROR on {config['name']}: {e}", flush=True)
            all_results.append({
                "config": config["name"], "method": config["method"],
                "r": config["r"], "block_size": 768 // config["r"],
                "error": str(e),
            })
        # Save incrementally after each config
        with open(results_file, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"Incremental save: {len(all_results)}/{len(CONFIGS)} configs done.", flush=True)

    # Summary
    print("\n" + "=" * 90, flush=True)
    print("BLOCK-SIZE ABLATION SUMMARY", flush=True)
    print("=" * 90, flush=True)
    print(f"{'Config':<25} {'Method':<10} {'r':>4} {'BS':>4} {'Params':>10} {'Acc':>8} {'F1':>8}", flush=True)
    print("-" * 90, flush=True)

    for r in all_results:
        if "error" in r:
            print(f"{r['config']:<25} {r['method']:<10} {r['r']:>4} {r['block_size']:>4} {'ERROR':>10}", flush=True)
        else:
            print(f"{r['config']:<25} {r['method']:<10} {r['r']:>4} {r['block_size']:>4} {r['adapter_params']:>10,} {r['accuracy']*100:>7.2f}% {r['f1']*100:>7.2f}%", flush=True)

    print(f"\nAll results saved to {results_file}", flush=True)


if __name__ == "__main__":
    main()
