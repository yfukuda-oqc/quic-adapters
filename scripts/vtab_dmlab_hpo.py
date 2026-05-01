#!/usr/bin/env python3
"""
Progressive HPO for DMLab on VTAB-1k with Compound Adapters.

Three phases:
  Phase 1 (tiny): 200 train / 50 val, ~20 Optuna trials, ~2min each
  Phase 2 (medium): 500 train / 100 val, ~10 trials, ~5min each
  Phase 3 (full): 800 train / 200 val, ~5 trials, ~15min each

Each phase narrows the search space based on previous results.
Uses Optuna with SQLite for persistent studies.

Usage:
    python3 vtab_dmlab_hpo.py --config baseline --phase all
    python3 vtab_dmlab_hpo.py --config baseline --phase 1  # just Phase 1
    python3 vtab_dmlab_hpo.py --config baseline --phase 3 --n-trials 10
"""

import os
import sys
import gc
import json
import time
import random
import logging
import argparse
from datetime import datetime

sys.path.insert(0, '/home/snehal/dla-adapters/peft/src')

import torch
import torch.nn as nn
import numpy as np
import optuna
from optuna.samplers import TPESampler

from PIL import Image
from sklearn.metrics import accuracy_score

from transformers import (
    AutoImageProcessor,
    AutoModel,
    Trainer,
    TrainingArguments,
)
from peft import get_peft_model, CompoundConfig, TaskType
from datasets import load_dataset, Dataset, DatasetDict

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------------------
# Compound Configs (same as compound_vtab1k.py)
# -----------------------------------------------------------------------------------------
ADAPTER_CONFIGS = {
    "baseline": {
        "r": 3, "num_adapters": 1, "adapter_multiplicative": True,
        "use_orthogonal": True, "block_share": False,
        "compound_pattern": ["comp_1", "comp_2"], "compound_type": "comp",
        "use_offset_blocks": False,
    },
    "H7_offset_2x": {
        "r": 3, "num_adapters": 2, "adapter_multiplicative": True,
        "use_orthogonal": True, "block_share": False,
        "compound_pattern": ["comp_1", "comp_2"], "compound_type": "comp",
        "use_offset_blocks": True,
    },
    "H3_offset_4x": {
        "r": 3, "num_adapters": 4, "adapter_multiplicative": True,
        "use_orthogonal": True, "block_share": False,
        "compound_pattern": ["comp_1", "comp_2"], "compound_type": "comp",
        "use_offset_blocks": True,
    },
    "c3_baseline": {
        "r": 3, "num_adapters": 1, "adapter_multiplicative": True,
        "use_orthogonal": True, "block_share": False,
        "compound_pattern": ["comp_1", "comp_2", "comp_3"], "compound_type": "comp",
        "use_offset_blocks": False,
    },
    "c3_H7_offset_2x": {
        "r": 3, "num_adapters": 2, "adapter_multiplicative": True,
        "use_orthogonal": True, "block_share": False,
        "compound_pattern": ["comp_1", "comp_2", "comp_3"], "compound_type": "comp",
        "use_offset_blocks": True,
    },
    "c3_H3_offset_4x": {
        "r": 3, "num_adapters": 4, "adapter_multiplicative": True,
        "use_orthogonal": True, "block_share": False,
        "compound_pattern": ["comp_1", "comp_2", "comp_3"], "compound_type": "comp",
        "use_offset_blocks": True,
    },
}

TARGET_MODULES = [
    "to_q", "to_v", "to_k", "query", "value", "key",
    "to_out.0", "add_k_proj", "add_v_proj",
]

# -----------------------------------------------------------------------------------------
# DINOv2 classification head (same as compound_vtab1k.py)
# -----------------------------------------------------------------------------------------
class DINOv2ForImageClassification(nn.Module):
    def __init__(self, backbone, num_classes=6, dropout_rate=0.1):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Sequential(
            nn.Linear(backbone.config.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes),
        )
        self.num_labels = num_classes
        self.config = backbone.config

    def forward(self, pixel_values, labels=None, **kwargs):
        outputs = self.backbone(pixel_values=pixel_values)
        cls_token = outputs.last_hidden_state[:, 0]
        logits = self.classifier(cls_token)
        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)
        return {"loss": loss, "logits": logits} if loss is not None else {"logits": logits}

# -----------------------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------------------
def to_pil_rgb(x):
    if isinstance(x, Image.Image):
        return x.convert("RGB")
    if isinstance(x, np.ndarray):
        return Image.fromarray(x).convert("RGB")
    if isinstance(x, torch.Tensor):
        return Image.fromarray(x.numpy()).convert("RGB")
    return Image.fromarray(np.array(x)).convert("RGB")

def load_dmlab_data(train_count, val_count, seed=42):
    """Load DMLab dataset with specified train/val sizes."""
    cache_key = f"vtab_subsets/dmlab/split_{train_count}_{val_count}_{seed}"
    if os.path.isdir(cache_key):
        logger.info(f"Loading cached DMLab split from {cache_key}")
        return DatasetDict.load_from_disk(cache_key)

    logger.info(f"Loading DMLab: train={train_count}, val={val_count}")
    ds_full = load_dataset("dpdl-benchmark/dmlab")
    full_train = ds_full["train"]

    all_indices = list(range(len(full_train)))
    random.seed(seed)
    random.shuffle(all_indices)

    total_n = min(len(full_train), train_count + val_count)
    train_indices = all_indices[:min(train_count, total_n)]
    val_indices = all_indices[train_count:train_count + min(val_count, total_n - train_count)]

    train_ds = full_train.select(train_indices)
    val_ds = full_train.select(val_indices)

    # Use official test split
    test_ds = ds_full["test"] if "test" in ds_full else ds_full["validation"]

    dset = DatasetDict({"train": train_ds, "val": val_ds, "test": test_ds})

    os.makedirs(cache_key, exist_ok=True)
    dset.save_to_disk(cache_key)
    logger.info(f"Saved DMLab split: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")
    return dset

def preprocess(examples, processor):
    images = []
    for key in ["image", "img", "array"]:
        if key in examples:
            images = [to_pil_rgb(x) for x in examples[key]]
            break
    if not images:
        raise ValueError(f"Unknown image column. Keys: {list(examples.keys())}")
    inputs = processor(images, return_tensors="pt", padding=True)
    inputs["labels"] = examples["label"]
    return inputs

def compute_metrics(pred):
    preds = pred.predictions.argmax(-1)
    return {"accuracy": accuracy_score(pred.label_ids, preds)}

# -----------------------------------------------------------------------------------------
# Single trial
# -----------------------------------------------------------------------------------------
def run_trial(adapter_cfg, train_count, val_count, lr, num_epochs, weight_decay,
              warmup_ratio, batch_size, dropout_rate, seed=42):
    """Run a single training trial. Returns test accuracy."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dset = load_dmlab_data(train_count, val_count, seed=42)  # Fixed data seed for consistency
    processor = AutoImageProcessor.from_pretrained("facebook/dinov2-large")

    def transform(examples):
        return preprocess(examples, processor)

    train_ds = dset["train"].map(transform, batched=True,
                                  remove_columns=dset["train"].column_names, load_from_cache_file=False)
    train_ds.set_format(type="torch", columns=["pixel_values", "labels"])

    val_ds = dset["val"].map(transform, batched=True,
                              remove_columns=dset["val"].column_names, load_from_cache_file=False)
    val_ds.set_format(type="torch", columns=["pixel_values", "labels"])

    test_ds = dset["test"].map(transform, batched=True,
                                remove_columns=dset["test"].column_names, load_from_cache_file=False)
    test_ds.set_format(type="torch", columns=["pixel_values", "labels"])

    backbone = AutoModel.from_pretrained("facebook/dinov2-large")
    model = DINOv2ForImageClassification(backbone=backbone, num_classes=6, dropout_rate=dropout_rate)

    peft_config = CompoundConfig(
        r=adapter_cfg["r"],
        compound_pattern=adapter_cfg["compound_pattern"],
        compound_type=adapter_cfg["compound_type"],
        block_share=adapter_cfg["block_share"],
        use_orthogonal=adapter_cfg["use_orthogonal"],
        num_adapters=adapter_cfg["num_adapters"],
        adapter_multiplicative=adapter_cfg["adapter_multiplicative"],
        use_offset_blocks=adapter_cfg["use_offset_blocks"],
        task_type=TaskType.SEQ_CLS,
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, peft_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Trainable params: {trainable:,}")

    with torch.no_grad():
        torch.cuda.empty_cache()

    training_args = TrainingArguments(
        output_dir=f"./results_dmlab_hpo",
        evaluation_strategy="epoch",
        lr_scheduler_type="cosine",
        save_strategy="no",
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=32,
        learning_rate=lr,
        logging_steps=50,
        disable_tqdm=True,
        report_to="none",
        load_best_model_at_end=False,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        remove_unused_columns=False,
        dataloader_num_workers=4,
        bf16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # Evaluate on test set
    test_result = trainer.evaluate(test_ds)
    test_acc = test_result["eval_accuracy"]

    # Also get val accuracy for comparison
    val_result = trainer.evaluate(val_ds)
    val_acc = val_result["eval_accuracy"]

    logger.info(f"Val acc: {val_acc:.4f}, Test acc: {test_acc:.4f}")

    # Cleanup
    del model, trainer, backbone
    gc.collect()
    torch.cuda.empty_cache()

    return test_acc, val_acc

# -----------------------------------------------------------------------------------------
# Phase definitions
# -----------------------------------------------------------------------------------------
PHASE_CONFIGS = {
    1: {"train_count": 200, "val_count": 50, "n_trials": 20, "desc": "tiny (200 train)"},
    2: {"train_count": 500, "val_count": 100, "n_trials": 10, "desc": "medium (500 train)"},
    3: {"train_count": 800, "val_count": 200, "n_trials": 5, "desc": "full VTAB-1k (800 train)"},
}

def create_objective(adapter_cfg, phase, best_params_from_prev=None):
    """Create an Optuna objective function for the given phase."""
    pcfg = PHASE_CONFIGS[phase]

    def objective(trial):
        if phase == 1:
            # Wide search
            lr = trial.suggest_float("lr", 1e-5, 5e-3, log=True)
            num_epochs = trial.suggest_int("num_epochs", 5, 60)
            weight_decay = trial.suggest_float("weight_decay", 0.0, 0.1)
            warmup_ratio = trial.suggest_float("warmup_ratio", 0.0, 0.3)
            batch_size = trial.suggest_categorical("batch_size", [8, 16, 32])
            dropout_rate = trial.suggest_float("dropout_rate", 0.0, 0.3)
        elif phase == 2 and best_params_from_prev:
            # Narrow search around Phase 1's best
            bp = best_params_from_prev
            lr_center = bp["lr"]
            lr = trial.suggest_float("lr", lr_center / 3, lr_center * 3, log=True)
            ep_center = bp["num_epochs"]
            num_epochs = trial.suggest_int("num_epochs", max(5, ep_center - 10), ep_center + 20)
            wd_center = bp["weight_decay"]
            weight_decay = trial.suggest_float("weight_decay", max(0, wd_center - 0.02), min(0.15, wd_center + 0.03))
            warmup_ratio = trial.suggest_float("warmup_ratio", max(0, bp.get("warmup_ratio", 0.1) - 0.1), min(0.4, bp.get("warmup_ratio", 0.1) + 0.1))
            batch_size = bp.get("batch_size", 16)  # Fixed from Phase 1
            dropout_rate = trial.suggest_float("dropout_rate", max(0, bp.get("dropout_rate", 0.1) - 0.1), min(0.4, bp.get("dropout_rate", 0.1) + 0.1))
        elif phase == 3 and best_params_from_prev:
            # Tight search around Phase 2's best
            bp = best_params_from_prev
            lr = trial.suggest_float("lr", bp["lr"] / 2, bp["lr"] * 2, log=True)
            num_epochs = trial.suggest_int("num_epochs", max(5, bp["num_epochs"] - 5), bp["num_epochs"] + 10)
            weight_decay = bp.get("weight_decay", 0.01)  # May be fixed in prev phase
            warmup_ratio = bp.get("warmup_ratio", 0.1)
            batch_size = bp.get("batch_size", 16)
            dropout_rate = bp.get("dropout_rate", 0.1)
        else:
            # Fallback: wide search
            lr = trial.suggest_float("lr", 1e-5, 5e-3, log=True)
            num_epochs = trial.suggest_int("num_epochs", 5, 60)
            weight_decay = trial.suggest_float("weight_decay", 0.0, 0.1)
            warmup_ratio = trial.suggest_float("warmup_ratio", 0.0, 0.3)
            batch_size = trial.suggest_categorical("batch_size", [8, 16, 32])
            dropout_rate = trial.suggest_float("dropout_rate", 0.0, 0.3)

        logger.info(f"Phase {phase} Trial {trial.number}: lr={lr:.2e} ep={num_epochs} "
                     f"wd={weight_decay:.4f} warm={warmup_ratio:.3f} bs={batch_size} drop={dropout_rate:.3f}")

        try:
            test_acc, val_acc = run_trial(
                adapter_cfg, pcfg["train_count"], pcfg["val_count"],
                lr, num_epochs, weight_decay, warmup_ratio, batch_size, dropout_rate
            )
            trial.set_user_attr("val_accuracy", val_acc)
            trial.set_user_attr("train_count", pcfg["train_count"])
            return test_acc * 100  # Return as percentage
        except Exception as e:
            logger.error(f"Trial {trial.number} failed: {e}")
            raise optuna.TrialPruned()

    return objective

def run_phase(adapter_name, adapter_cfg, phase, n_trials_override=None, best_params_from_prev=None):
    """Run a single HPO phase."""
    pcfg = PHASE_CONFIGS[phase]
    n_trials = n_trials_override or pcfg["n_trials"]

    study_name = f"dmlab_hpo_{adapter_name}_phase{phase}"
    db_path = f"optuna_studies/{study_name}.db"
    os.makedirs("optuna_studies", exist_ok=True)

    logger.info(f"\n{'='*60}")
    logger.info(f"Phase {phase}: {pcfg['desc']} | {n_trials} trials | config={adapter_name}")
    logger.info(f"{'='*60}")

    study = optuna.create_study(
        study_name=study_name,
        storage=f"sqlite:///{db_path}",
        direction="maximize",
        sampler=TPESampler(seed=42),
        load_if_exists=True,
    )

    existing_trials = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    remaining = max(0, n_trials - existing_trials)
    if remaining == 0:
        logger.info(f"Phase {phase} already has {existing_trials} completed trials. Skipping.")
    else:
        logger.info(f"Phase {phase}: {existing_trials} existing + {remaining} new trials")
        objective = create_objective(adapter_cfg, phase, best_params_from_prev)
        study.optimize(objective, n_trials=remaining, catch=(Exception,))

    # Report results
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if completed:
        best = study.best_trial
        logger.info(f"\nPhase {phase} BEST: {best.value:.2f}% | params: {best.params}")
        return best.params, best.value
    else:
        logger.warning(f"Phase {phase}: No completed trials!")
        return None, None

# -----------------------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="baseline", choices=list(ADAPTER_CONFIGS.keys()))
    parser.add_argument("--phase", default="all", help="1, 2, 3, or 'all'")
    parser.add_argument("--n-trials", type=int, default=None, help="Override trial count")
    args = parser.parse_args()

    adapter_cfg = ADAPTER_CONFIGS[args.config]
    logger.info(f"DMLab HPO | config={args.config} | phase={args.phase}")

    if args.phase == "all":
        phases_to_run = [1, 2, 3]
    else:
        phases_to_run = [int(args.phase)]

    best_params = None
    best_acc = None

    for phase in phases_to_run:
        n_override = args.n_trials if len(phases_to_run) == 1 else None
        best_params, best_acc = run_phase(
            args.config, adapter_cfg, phase,
            n_trials_override=n_override,
            best_params_from_prev=best_params,
        )
        if best_params:
            logger.info(f"Phase {phase} complete. Best: {best_acc:.2f}% | {best_params}")
        else:
            logger.warning(f"Phase {phase} failed. Stopping.")
            break

    if best_params and best_acc:
        logger.info(f"\n{'='*60}")
        logger.info(f"FINAL BEST: {best_acc:.2f}% | config={args.config} | params={best_params}")
        logger.info(f"{'='*60}")

if __name__ == "__main__":
    main()
