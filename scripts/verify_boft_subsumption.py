#!/usr/bin/env python3
"""
T58v3: BOFT Subsumption Experiment

Strategy: replicate BOFT first (exact param match at 746K ≈ paper's 750K),
then show QuIC compound equivalent matches, then C1+C2 extends.

Phase 1: Run PEFT's BOFTConfig(m=2, b=8) on ALL linears → target 92.40% on MRPC
Phase 2: Run QuIC CompoundConfig equivalent → must match BOFT accuracy
Phase 3: Run QuIC C1+C2 variants → show compound amplification at fewer params

BOFT paper Table 7 hyperparams for MRPC:
  batch_size=32, epochs=16, lr=8e-4, boft_dropout=0.1, max_seq_len=320

Target modules: ALL linear layers in encoder (72 modules) — Section A.1:
  "apply OFT and BOFT to every linear layer in every transformer block"

Verified param count: BOFTConfig(m=2,b=8) ALL linears = 746,496 ≈ paper's 750K
"""

import os
import sys
import json
import time
import gc
import random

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

# Use local peft
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "peft", "src"))
from peft import get_peft_model, CompoundConfig, BOFTConfig, TaskType


MODEL_NAME = "microsoft/deberta-v3-base"
TASK = "mrpc"
SEEDS = [42, 123, 456]

# ALL linear layers in DeBERTa encoder (matches BOFT paper Section A.1)
ALL_LINEAR_TARGETS = [
    "query_proj", "key_proj", "value_proj",
    "attention.output.dense",
    "intermediate.dense",
    "output.dense",
]

# BOFT paper Table 7 hyperparams for MRPC — per method
OFT_HYPERPARAMS = {
    "per_device_train_batch_size": 32,
    "per_device_eval_batch_size": 64,
    "num_train_epochs": 14,
    "learning_rate": 9e-4,
    "max_seq_length": 320,
    "warmup_ratio": 0.06,
    "weight_decay": 0.01,
    "lr_scheduler_type": "cosine",
}
BOFT_HYPERPARAMS = {
    "per_device_train_batch_size": 32,
    "per_device_eval_batch_size": 64,
    "num_train_epochs": 16,
    "learning_rate": 8e-4,
    "max_seq_length": 320,
    "warmup_ratio": 0.06,
    "weight_decay": 0.01,
    "lr_scheduler_type": "cosine",
}

# Configs to test
CONFIGS = {
    # Phase 1a: PEFT BOFT m=2 baseline (ground truth — now works without CUDA)
    "BOFT_m2_b8": dict(
        method="boft",
        boft_block_size=8,
        boft_n_butterfly_factor=2,
        boft_dropout=0.1,
        description="PEFT BOFT(m=2,b=8) — paper baseline, target 92.40%",
        hyperparams=BOFT_HYPERPARAMS,
    ),
    # Phase 1b: PEFT OFT baseline (= BOFT m=1)
    "OFT_b8": dict(
        method="boft",
        boft_block_size=8,
        boft_n_butterfly_factor=1,
        boft_dropout=0.1,
        description="PEFT OFT(b=8, m=1) — OFT baseline, target 92.16%",
        hyperparams=OFT_HYPERPARAMS,
    ),
    # Phase 2: QuIC C1 = OFT equivalent (should match OFT_b8 exactly)
    "QuIC_C1_r96": dict(
        method="compound",
        r=96,
        compound_pattern=["comp_1"],
        num_adapters=1,
        use_offset_blocks=False,
        mult_dropout=0.1,
        description="QuIC C1 r=96, 1 adapter — should match OFT_b8",
        hyperparams=OFT_HYPERPARAMS,
    ),
    # Phase 3: QuIC C1 + butterfly (= BOFT m=2 equivalent)
    "QuIC_C1_butterfly_m2": dict(
        method="compound",
        r=96,
        compound_pattern=["comp_1"],
        num_adapters=2,
        use_offset_blocks=True,
        offset_type="butterfly",
        mult_dropout=0.1,
        description="QuIC C1 + butterfly m=2 — should match BOFT_m2_b8",
        hyperparams=BOFT_HYPERPARAMS,
    ),
    # Phase 4: QuIC C1+C2 + butterfly (compound amplification — our novel contribution)
    "QuIC_C1C2_butterfly_m2": dict(
        method="compound",
        r=96,
        compound_pattern=["comp_1", "comp_2"],
        num_adapters=2,
        use_offset_blocks=True,
        offset_type="butterfly",
        mult_dropout=0.1,
        description="QuIC C1+C2 + butterfly — compound amplification, fewer params",
        hyperparams=BOFT_HYPERPARAMS,
    ),
}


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


def run_single(config_name, config, seed, tokenized_train, tokenized_val, tokenizer):
    import tempfile
    set_seed(seed)

    num_labels = 2
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=num_labels
    )

    hp = config["hyperparams"]

    if config["method"] == "boft":
        peft_config = BOFTConfig(
            boft_block_size=config["boft_block_size"],
            boft_n_butterfly_factor=config["boft_n_butterfly_factor"],
            boft_dropout=config["boft_dropout"],
            task_type=TaskType.SEQ_CLS,
            target_modules=ALL_LINEAR_TARGETS,
        )
    elif config["method"] == "compound":
        peft_config = CompoundConfig(
            r=config["r"],
            compound_pattern=config["compound_pattern"],
            compound_type="comp",
            num_adapters=config["num_adapters"],
            adapter_multiplicative=True,
            use_orthogonal=True,
            use_offset_blocks=config["use_offset_blocks"],
            block_share=False,
            mult_dropout=config.get("mult_dropout", 0.0),
            task_type=TaskType.SEQ_CLS,
            target_modules=ALL_LINEAR_TARGETS,
        )
    else:
        raise ValueError(f"Unknown method: {config['method']}")

    model = get_peft_model(model, peft_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"\n{'='*70}")
    print(f"Config: {config_name} | {config['description']}")
    print(f"Seed: {seed} | Trainable: {trainable:,} ({trainable/total*100:.4f}%)")
    print(f"{'='*70}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with tempfile.TemporaryDirectory() as tmp_dir:
        training_args = TrainingArguments(
            output_dir=tmp_dir,
            per_device_train_batch_size=hp["per_device_train_batch_size"],
            per_device_eval_batch_size=hp["per_device_eval_batch_size"],
            num_train_epochs=hp["num_train_epochs"],
            learning_rate=hp["learning_rate"],
            warmup_ratio=hp["warmup_ratio"],
            weight_decay=hp["weight_decay"],
            lr_scheduler_type=hp["lr_scheduler_type"],
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            greater_is_better=True,
            # DeBERTa-v2/v3 attention masking overflows in fp16/bf16 with transformers 4.36
            bf16=False,
            logging_steps=50,
            report_to="none",
            seed=seed,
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
        "config": config_name,
        "method": config["method"],
        "description": config["description"],
        "seed": seed,
        "trainable_params": trainable,
        "accuracy": accuracy,
        "f1": f1,
        "train_time_s": train_time,
        "peak_gpu_gb": peak_mem,
    }
    print(f"Result: accuracy={accuracy:.4f}, f1={f1:.4f}, params={trainable:,}, time={train_time:.0f}s, peak_mem={peak_mem:.2f}GB")

    del model, trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def main():
    print("T58v3: BOFT Subsumption Experiment on MRPC")
    print(f"Model: {MODEL_NAME}")
    print(f"BOFT hyperparams: {json.dumps(BOFT_HYPERPARAMS, indent=2)}")
    print(f"Target modules: {ALL_LINEAR_TARGETS}")
    print(f"Seeds: {SEEDS}")
    print()

    # Load and tokenize dataset once
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    dataset = load_dataset("glue", TASK)

    max_len = BOFT_HYPERPARAMS["max_seq_length"]

    def tokenize_fn(examples):
        result = tokenizer(
            examples["sentence1"], examples["sentence2"],
            padding="max_length", truncation=True, max_length=max_len,
        )
        if "label" in examples:
            result["labels"] = examples["label"]
        return result

    tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=dataset["train"].column_names)
    tokenized_train = tokenized["train"]
    tokenized_val = tokenized["validation"]

    # Run all configs × seeds
    all_results = []
    for config_name, config in CONFIGS.items():
        for seed in SEEDS:
            result = run_single(config_name, config, seed, tokenized_train, tokenized_val, tokenizer)
            all_results.append(result)

    # Summary table
    print("\n" + "=" * 90)
    print("SUMMARY — T58v3: BOFT Subsumption Experiment")
    print("=" * 90)
    print(f"{'Config':<22} {'Method':<10} {'Params':>10} {'Seed 42':>10} {'Seed 123':>10} {'Seed 456':>10} {'Mean':>10} {'Std':>8}")
    print("-" * 90)

    for config_name in CONFIGS:
        config_results = [r for r in all_results if r["config"] == config_name]
        params = config_results[0]["trainable_params"]
        method = config_results[0]["method"]
        accs = [r["accuracy"] for r in config_results]
        mean_acc = np.mean(accs)
        std_acc = np.std(accs)
        acc_strs = [f"{a*100:.2f}%" for a in accs]
        print(f"{config_name:<22} {method:<10} {params:>10,} {acc_strs[0]:>10} {acc_strs[1]:>10} {acc_strs[2]:>10} {mean_acc*100:.2f}%  ±{std_acc*100:.2f}")

    print("-" * 90)
    print(f"BOFT (m=2,b=8) paper reference: 92.40% at 750K params")
    print(f"OFT  (b=16)    paper reference: 92.16% at 790K params")
    print()

    # Save results
    results_file = os.path.join(os.path.dirname(__file__), "results", "t58v3_boft_subsumption_mrpc.json")
    os.makedirs(os.path.dirname(results_file), exist_ok=True)
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Results saved to {results_file}")


if __name__ == "__main__":
    main()
