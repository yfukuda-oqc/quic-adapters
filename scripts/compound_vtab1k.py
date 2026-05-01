#!/usr/bin/env python3
"""
VTAB-1k experiments with Compound Adapters on DINOv2-Large.

Runs 5 VTAB tasks sequentially with a specified compound adapter config.
Outputs a JSON summary line per task at the end.

Usage:
    python3 compound_vtab1k.py --config baseline
    python3 compound_vtab1k.py --config H7_offset_2x --seed 123
    python3 compound_vtab1k.py --config H3_offset_4x --debug
"""

import os
import sys
import gc
import copy
import json
import time
import random
import logging
import argparse
import itertools
import importlib
from datetime import datetime
import tempfile

# Use local peft
sys.path.insert(0, '/home/snehal/dla-adapters/peft/src')

import torch
import torch.nn as nn
import numpy as np
import pandas as pd

from PIL import Image
from sklearn.metrics import accuracy_score

from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForImageClassification,
    Dinov2ForImageClassification,
    Trainer,
    TrainingArguments,
)
from peft import get_peft_model, CompoundConfig, TaskType
from experiment_utils import IncrementalResults

from datasets import load_dataset, Dataset, DatasetDict

# -----------------------------------------------------------------------------------------
# Logging Configuration
# -----------------------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------------------
# Adapter Configs
# -----------------------------------------------------------------------------------------
ADAPTER_CONFIGS = {
    "baseline": {
        "r": 3,
        "num_adapters": 1,
        "adapter_multiplicative": True,
        "use_orthogonal": True,
        "block_share": False,
        "compound_pattern": ["comp_1", "comp_2"],
        "compound_type": "comp",
        "use_offset_blocks": False,
    },
    "H7_offset_2x": {
        "r": 3,
        "num_adapters": 2,
        "adapter_multiplicative": True,
        "use_orthogonal": True,
        "block_share": False,
        "compound_pattern": ["comp_1", "comp_2"],
        "compound_type": "comp",
        "use_offset_blocks": True,
    },
    "H3_offset_4x": {
        "r": 3,
        "num_adapters": 4,
        "adapter_multiplicative": True,
        "use_orthogonal": True,
        "block_share": False,
        "compound_pattern": ["comp_1", "comp_2"],
        "compound_type": "comp",
        "use_offset_blocks": True,
    },
    # C1+C2+C3 configs — compound amplification (fewer params, same structure)
    "c3_baseline": {
        "r": 3,
        "num_adapters": 1,
        "adapter_multiplicative": True,
        "use_orthogonal": True,
        "block_share": False,
        "compound_pattern": ["comp_1", "comp_2", "comp_3"],
        "compound_type": "comp",
        "use_offset_blocks": False,
    },
    "c3_H7_offset_2x": {
        "r": 3,
        "num_adapters": 2,
        "adapter_multiplicative": True,
        "use_orthogonal": True,
        "block_share": False,
        "compound_pattern": ["comp_1", "comp_2", "comp_3"],
        "compound_type": "comp",
        "use_offset_blocks": True,
    },
    "c3_H3_offset_4x": {
        "r": 3,
        "num_adapters": 4,
        "adapter_multiplicative": True,
        "use_orthogonal": True,
        "block_share": False,
        "compound_pattern": ["comp_1", "comp_2", "comp_3"],
        "compound_type": "comp",
        "use_offset_blocks": True,
    },
}

# -----------------------------------------------------------------------------------------
# Dataset Configs (5 VTAB tasks)
# -----------------------------------------------------------------------------------------
VTAB_DATASET_CONFIGS = {
    "cifar100": {
        "path": "cifar100",
        "num_classes": 100,
        "splits": {"train": "train", "val": "train", "test": "test"},
        "label_key": "fine_label",
        "learning_rate": 8e-4,
        "train_count": 800,
        "val_count": 200,
        "num_epochs": 15,
    },
    "pets": {
        "path": "timm/oxford-iiit-pet",
        "num_classes": 37,
        "splits": {"train": "train", "val": "train", "test": "test"},
        "label_key": "label",
        "learning_rate": 2e-3,
        "train_count": 800,
        "val_count": 200,
        "num_epochs": 5,
    },
    "svhn": {
        "path": "ufldl-stanford/svhn",
        "config": "cropped_digits",
        "num_classes": 10,
        "splits": {"train": "train", "val": "train", "test": "test"},
        "label_key": "label",
        "learning_rate": 2e-3,
        "train_count": 800,
        "val_count": 200,
        "num_epochs": 10,
    },
    "resisc45": {
        "path": "timm/resisc45",
        "num_classes": 45,
        "splits": {"train": "train", "val": "train", "test": "test"},
        "label_key": "label",
        "learning_rate": 5e-5,
        "train_count": 800,
        "val_count": 200,
        "num_epochs": 60,
    },
    "dmlab": {
        "path": "dpdl-benchmark/dmlab",
        "num_classes": 6,
        "splits": {"train": "train", "val": "train", "test": "test"},
        "label_key": "label",
        "learning_rate": 9e-4,
        "train_count": 800,
        "val_count": 200,
        "num_epochs": 5,
    },
}

TARGET_MODULES = [
    "to_q", "to_v", "to_k", "query", "value", "key",
    "to_out.0", "add_k_proj", "add_v_proj",
]

# -----------------------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------------------
def generate_unique_seed():
    return int(time.time() * 1000) & 0xffffffff

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def free_memory():
    gc.collect()
    torch.cuda.empty_cache()

def reload_peft():
    import peft
    importlib.reload(peft)

# -----------------------------------------------------------------------------------------
# DINOv2 backbone + classification head
# -----------------------------------------------------------------------------------------
class DINOv2ForImageClassification(nn.Module):
    def __init__(self, backbone, num_classes, dropout_rate=0.1):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(backbone.config.hidden_size, num_classes)
        self.config = backbone.config

    def forward(
        self,
        pixel_values=None,
        labels=None,
        input_ids=None,
        attention_mask=None,
        **kwargs
    ):
        if pixel_values is None:
            raise ValueError("You have to specify pixel_values")

        outputs = self.backbone(pixel_values=pixel_values)
        pooled_output = outputs.last_hidden_state[:, 0]
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)
        return {"loss": loss, "logits": logits} if loss is not None else {"logits": logits}

# -----------------------------------------------------------------------------------------
# VTAB data loading
# -----------------------------------------------------------------------------------------
def to_pil_rgb(img):
    """Convert np.ndarray or PIL.Image to a PIL RGB image."""
    if isinstance(img, np.ndarray):
        return Image.fromarray(img).convert("RGB")
    elif hasattr(img, "convert"):
        return img.convert("RGB")
    else:
        raise TypeError(f"Unrecognized image type: {type(img)}")

def _stream_n_items(dataset_path, config_name, split_name, n):
    if config_name:
        streamed = load_dataset(
            dataset_path, config_name, split=split_name,
            streaming=True, trust_remote_code=True
        )
    else:
        streamed = load_dataset(dataset_path, split=split_name, streaming=True)

    out_list = []
    for i, item in enumerate(streamed):
        if i >= n:
            break
        out_list.append(item)
    return Dataset.from_list(out_list)

def _manual_split_from_single(ds, train_n, val_n, seed=None):
    total_n = train_n + val_n
    actual_n = min(len(ds), total_n)
    all_indices = list(range(len(ds)))
    if seed is not None:
        random.seed(seed)
    random.shuffle(all_indices)
    subset_indices = all_indices[:actual_n]
    split_train_n = min(train_n, actual_n)
    split_val_n = min(val_n, actual_n - split_train_n)
    train_indices = subset_indices[:split_train_n]
    val_indices = subset_indices[split_train_n:split_train_n + split_val_n]
    train_ds = ds.select(train_indices)
    val_ds = ds.select(val_indices)
    return train_ds, val_ds

def download_vtab_subset_with_test(
    dataset_name, dataset_path, train_split, val_split, test_split,
    label_key, train_count=800, val_count=200, config_name=None
):
    local_dir = os.path.join("vtab_subsets", dataset_name)
    os.makedirs(local_dir, exist_ok=True)
    subset_path = os.path.join(local_dir, "dataset_dict_with_test")

    if os.path.isdir(subset_path):
        logger.info(f"[INFO] Loading cached VTAB subset+test for '{dataset_name}' from {subset_path}")
        return DatasetDict.load_from_disk(subset_path)

    do_streaming = (dataset_name == "dtd" or dataset_name == "sun397")

    if do_streaming:
        logger.info("[INFO] Using streaming approach")
        train_ds_full = _stream_n_items(dataset_path, config_name, train_split, train_count + val_count)
        train_ds, val_ds = _manual_split_from_single(train_ds_full, train_count, val_count)
        test_ds = load_dataset(dataset_path, config_name, split=test_split, streaming=False, trust_remote_code=True)
        test_ds = test_ds.with_format("torch")
    else:
        logger.info("[INFO] Using normal load approach")
        if config_name:
            ds_full = load_dataset(dataset_path, config_name, trust_remote_code=True)
        else:
            ds_full = load_dataset(dataset_path)

        splits_available = list(ds_full.keys())

        if train_split in splits_available:
            full_train = ds_full[train_split]
        else:
            logger.warning(f"[WARNING] No split '{train_split}' found. Using first available: {splits_available[0]}")
            full_train = ds_full[splits_available[0]]

        train_ds, val_ds = _manual_split_from_single(full_train, train_count, val_count)

        if test_split and test_split in splits_available:
            test_ds = ds_full[test_split]
        else:
            possible_test_keys = ["test", "validation"]
            for k in possible_test_keys:
                if k in splits_available:
                    logger.info(f"[INFO] Using split '{k}' as test for {dataset_name}")
                    test_ds = ds_full[k]
                    break
            else:
                raise ValueError(f"No official test split found for {dataset_name}. Found: {splits_available}")

    logger.info(f"val = {len(val_ds)}")

    dset_dict = DatasetDict({
        "train": train_ds,
        "val": val_ds,
        "test": test_ds,
    })

    dset_dict.save_to_disk(subset_path)
    logger.info(f"[INFO] Saved dataset with train/val/test for '{dataset_name}' to {subset_path}")
    return dset_dict

def preprocess_function(examples, image_processor, label_key):
    if "img" in examples:
        images = [to_pil_rgb(x) for x in examples["img"]]
    elif "array" in examples:
        images = [to_pil_rgb(x) for x in examples["array"]]
    elif "image" in examples:
        images = [to_pil_rgb(x) for x in examples["image"]]
    else:
        raise ValueError(f"Unknown image column in dataset. Keys: {examples.keys()}")

    inputs = image_processor(images, return_tensors="pt", padding=True)
    inputs["labels"] = examples[label_key]
    return inputs

# -----------------------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------------------
def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc}

# -----------------------------------------------------------------------------------------
# Compound adapter config
# -----------------------------------------------------------------------------------------
def get_compound_config(adapter_cfg):
    return CompoundConfig(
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

# -----------------------------------------------------------------------------------------
# Single experiment run
# -----------------------------------------------------------------------------------------
def run_experiment(
    dataset_name, dataset_config, adapter_cfg, debug=False, seed=None
):
    if seed is not None:
        set_seed(seed)

    train_count = 10 if debug else dataset_config.get("train_count", 800)
    val_count = 10 if debug else dataset_config.get("val_count", 200)
    path = dataset_config["path"]
    config_name = dataset_config.get("config", None)
    train_split = dataset_config["splits"]["train"]
    val_split = dataset_config["splits"]["train"]
    test_split = dataset_config["splits"].get("test", None)
    label_key = dataset_config["label_key"]
    num_classes = dataset_config["num_classes"]
    base_lr = dataset_config["learning_rate"]
    num_epochs = dataset_config.get("num_epochs", 20)

    dset = download_vtab_subset_with_test(
        dataset_name=dataset_name,
        dataset_path=path,
        train_split=train_split,
        val_split=val_split,
        test_split=test_split,
        label_key=label_key,
        train_count=train_count,
        val_count=val_count,
        config_name=config_name,
    )

    image_processor = AutoImageProcessor.from_pretrained("facebook/dinov2-large")

    def transform_func(examples):
        return preprocess_function(examples, image_processor, label_key)

    train_dataset = dset["train"].map(
        transform_func, batched=True,
        remove_columns=dset["train"].column_names,
        load_from_cache_file=False,
    )
    train_dataset.set_format(type="torch", columns=["pixel_values", "labels"])

    eval_dataset = dset["val"].map(
        transform_func, batched=True,
        remove_columns=dset["val"].column_names,
        load_from_cache_file=False,
    )
    eval_dataset.set_format(type="torch", columns=["pixel_values", "labels"])

    test_dataset = dset["test"].map(
        transform_func, batched=True,
        remove_columns=dset["test"].column_names,
        load_from_cache_file=False,
    )
    test_dataset.set_format(type="torch", columns=["pixel_values", "labels"])

    backbone = AutoModel.from_pretrained("facebook/dinov2-large")
    base_model = DINOv2ForImageClassification(
        backbone=backbone, num_classes=num_classes, dropout_rate=0.1
    )

    peft_config = get_compound_config(adapter_cfg)
    model = get_peft_model(base_model, peft_config)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")

    training_args_dict = dict(
        output_dir=f"./results_{dataset_name}",
        evaluation_strategy="epoch",
        lr_scheduler_type="cosine",
        save_strategy="no",
        num_train_epochs=num_epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        learning_rate=base_lr,
        logging_steps=20,
        disable_tqdm=False,
        report_to="none",
        load_best_model_at_end=False,
        metric_for_best_model="accuracy",
        warmup_ratio=0.1,
        weight_decay=0.02,
        remove_unused_columns=False,
        bf16=torch.cuda.is_available(),
        dataloader_num_workers=4,
    )
    if debug:
        training_args_dict["num_train_epochs"] = 3

    training_args = TrainingArguments(**training_args_dict)

    class BestMetricCallback(Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.best_metric = float('-inf')

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            result = super().evaluate(
                eval_dataset=eval_dataset, ignore_keys=ignore_keys,
                metric_key_prefix=metric_key_prefix,
            )
            acc = result.get("eval_accuracy", float('-inf'))
            if acc > self.best_metric:
                self.best_metric = acc
            return result

    trainer = BestMetricCallback(
        model=model, args=training_args,
        train_dataset=train_dataset, eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )

    logger.info(f"Starting training on '{dataset_name}' with adapter config: {adapter_cfg}")
    trainer.train()

    final_eval_results = trainer.evaluate()
    best_acc = trainer.best_metric
    final_acc = final_eval_results.get("eval_accuracy", 0.0)

    test_results = trainer.evaluate(eval_dataset=test_dataset)
    test_acc = test_results.get("eval_accuracy", 0.0)

    logger.info(f"[{dataset_name}] Final test accuracy: {test_acc:.3%}")

    del trainer, model
    free_memory()

    return {
        "test_acc": test_acc,
        "val_acc": final_acc,
        "best_val_acc": best_acc,
        "trainable_params": trainable_params,
    }

# -----------------------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="VTAB-1k experiments with Compound Adapters")
    parser.add_argument(
        "--config", required=True,
        choices=list(ADAPTER_CONFIGS.keys()),
        help="Adapter config name: baseline, H7_offset_2x, H3_offset_4x",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--tasks", nargs="+", default=None, help="Run only these tasks (default: all)")
    parser.add_argument("--debug", action="store_true", help="Debug mode: reduced data and epochs")
    args = parser.parse_args()

    adapter_cfg = ADAPTER_CONFIGS[args.config]
    logger.info(f"Running VTAB-1k with config={args.config}, seed={args.seed}, debug={args.debug}")
    logger.info(f"Adapter config: {adapter_cfg}")

    # Incremental results for resume support
    incr_results = IncrementalResults(
        f"results/vtab_{args.config}_results.json",
        metadata={"model": "dinov2-large", "config": args.config},
    )

    summary_lines = []

    tasks_to_run = {k: v for k, v in VTAB_DATASET_CONFIGS.items()
                     if args.tasks is None or k in args.tasks}
    for task_name, task_config in tasks_to_run.items():
        if incr_results.has_result(args.config, task_name):
            logger.info(f"Skipping {args.config}/{task_name} — already done")
            continue

        logger.info(f"\n{'='*60}")
        logger.info(f"=== Task: {task_name} ===")
        logger.info(f"{'='*60}")

        reload_peft()
        free_memory()

        result = run_experiment(
            dataset_name=task_name,
            dataset_config=task_config,
            adapter_cfg=adapter_cfg,
            debug=args.debug,
            seed=args.seed,
        )

        summary = {
            "task": task_name,
            "config": args.config,
            "seed": args.seed,
            "test_acc": round(result["test_acc"] * 100, 2),
            "val_acc": round(result["val_acc"] * 100, 2),
            "best_val_acc": round(result["best_val_acc"] * 100, 2),
            "params": result["trainable_params"],
        }
        summary_lines.append(summary)
        # Save incrementally for resume support
        incr_results.add(args.config, task_name, {
            "test_acc": summary["test_acc"],
            "val_acc": summary["val_acc"],
            "best_val_acc": summary["best_val_acc"],
            "params": summary["params"],
            "seed": args.seed,
        })
        # Print as JSON for easy parsing
        print(f"RESULT: {json.dumps(summary)}", flush=True)

    # Final summary
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    for s in summary_lines:
        print(json.dumps(s))

if __name__ == "__main__":
    main()
