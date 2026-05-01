"""
Optuna HPO for compound adapters on GLUE tasks.

Incorporates all experimental learnings:
  - Proper task-specific metric_for_best_model (not eval_loss)
  - label_smoothing_factor=0.0 for STSB (regression, not classification)
  - H1 (more modules) and H3 (offset blocks) are the best configs
  - H6 (combined) needs lower LR to avoid collapse → Optuna finds it
  - Additive adapters excluded (confirmed dead)
  - Batch size matters for small datasets (RTE: fewer steps at large batch)

Usage:
  # HPO phase: search for best hyperparams (80 trials)
  python glue_optuna_hpo.py --task rte --n-trials 80 --skip-validation

  # Validate-only: re-run top configs with 3 seeds (after HPO is done)
  python glue_optuna_hpo.py --task rte --validate-only --n-validate 3

  # Resume a crashed/stopped study (Optuna auto-resumes from SQLite)
  python glue_optuna_hpo.py --task rte --n-trials 80 --skip-validation

  # Fresh study with new name (avoids biased TPE priors from old runs)
  python glue_optuna_hpo.py --task rte --study-name compound_hpo_rte_v2

Metric: uses log-best (best metric seen during training, not final eval).

Storage: SQLite in optuna_studies/ (survives crashes, resumable)
"""

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import argparse
import copy
import gc
import json
import logging
import random
import tempfile
from datetime import datetime
from math import log10

import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from datasets import load_dataset
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, matthews_corrcoef
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from peft import CompoundConfig, TaskType, get_peft_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("optuna-hpo")

MODEL_NAME = "microsoft/deberta-v3-base"
MAX_LENGTH = 128

# ---------------------------------------------------------------------------
# Adapter configurations — all proven configs from experiments
# ---------------------------------------------------------------------------
BASE_MODULES = ["query_proj", "key_proj", "value_proj", "output.dense"]
WIDE_MODULES = ["query_proj", "key_proj", "value_proj", "output.dense", "intermediate.dense"]

ADAPTER_CONFIGS = {
    # --- C1+C2 configs (original) ---
    "baseline": dict(
        compound_pattern=["comp_1", "comp_2"], num_adapters=1, r=3,
        adapter_multiplicative=True, use_offset_blocks=False,
        target_modules=BASE_MODULES,
    ),
    "H1_more_modules": dict(
        compound_pattern=["comp_1", "comp_2"], num_adapters=1, r=3,
        adapter_multiplicative=True, use_offset_blocks=False,
        target_modules=WIDE_MODULES,
    ),
    "H3_offset_4x": dict(
        compound_pattern=["comp_1", "comp_2"], num_adapters=4, r=3,
        adapter_multiplicative=True, use_offset_blocks=True,
        target_modules=BASE_MODULES,
    ),
    "H7_offset_2x": dict(
        compound_pattern=["comp_1", "comp_2"], num_adapters=2, r=3,
        adapter_multiplicative=True, use_offset_blocks=True,
        target_modules=BASE_MODULES,
    ),
    "H6_offset_wide": dict(
        compound_pattern=["comp_1", "comp_2"], num_adapters=4, r=3,
        adapter_multiplicative=True, use_offset_blocks=True,
        target_modules=WIDE_MODULES,
    ),
    "H8_offset_2x_wide": dict(
        compound_pattern=["comp_1", "comp_2"], num_adapters=2, r=3,
        adapter_multiplicative=True, use_offset_blocks=True,
        target_modules=WIDE_MODULES,
    ),
    # --- C1+C2+C3 configs (~3.9x fewer params than C1+C2 equivalents) ---
    "c3_baseline": dict(
        compound_pattern=["comp_1", "comp_2", "comp_3"], num_adapters=1, r=3,
        adapter_multiplicative=True, use_offset_blocks=False,
        target_modules=BASE_MODULES,
    ),
    "c3_H7_offset_2x": dict(
        compound_pattern=["comp_1", "comp_2", "comp_3"], num_adapters=2, r=3,
        adapter_multiplicative=True, use_offset_blocks=True,
        target_modules=BASE_MODULES,
    ),
    "c3_H3_offset_4x": dict(
        compound_pattern=["comp_1", "comp_2", "comp_3"], num_adapters=4, r=3,
        adapter_multiplicative=True, use_offset_blocks=True,
        target_modules=BASE_MODULES,
    ),
    "c3_H8_offset_2x_wide": dict(
        compound_pattern=["comp_1", "comp_2", "comp_3"], num_adapters=2, r=3,
        adapter_multiplicative=True, use_offset_blocks=True,
        target_modules=WIDE_MODULES,
    ),
    # --- Left-multiply configs (rotation_mode="left", matches BOFT direction) ---
    "L_baseline": dict(
        compound_pattern=["comp_1", "comp_2"], num_adapters=1, r=3,
        adapter_multiplicative=True, use_offset_blocks=False,
        target_modules=BASE_MODULES, rotation_mode="left",
    ),
    "L_H3_offset_4x": dict(
        compound_pattern=["comp_1", "comp_2"], num_adapters=4, r=3,
        adapter_multiplicative=True, use_offset_blocks=True,
        target_modules=BASE_MODULES, rotation_mode="left",
    ),
    "L_H7_offset_2x": dict(
        compound_pattern=["comp_1", "comp_2"], num_adapters=2, r=3,
        adapter_multiplicative=True, use_offset_blocks=True,
        target_modules=BASE_MODULES, rotation_mode="left",
    ),
    "L_H6_offset_wide": dict(
        compound_pattern=["comp_1", "comp_2"], num_adapters=4, r=3,
        adapter_multiplicative=True, use_offset_blocks=True,
        target_modules=WIDE_MODULES, rotation_mode="left",
    ),
}

C3_CONFIG_NAMES = [k for k in ADAPTER_CONFIGS if k.startswith("c3_")]
LEFT_CONFIG_NAMES = [k for k in ADAPTER_CONFIGS if k.startswith("L_")]
C2_CONFIG_NAMES = [k for k in ADAPTER_CONFIGS if not k.startswith("c3_")]

# Task-specific metric for best model selection
TASK_METRIC = {
    "stsb": ("eval_combined_score",      True),
    "cola": ("eval_matthews_correlation", True),
    "rte":  ("eval_accuracy",            True),
    "mrpc": ("eval_accuracy",            True),
    "sst2": ("eval_accuracy",            True),
    "qqp":  ("eval_accuracy",            True),
    "mnli": ("eval_accuracy",            True),
    "qnli": ("eval_accuracy",            True),
    "wnli": ("eval_accuracy",            True),
}

# Search ranges per task (C1+C2 — original)
TASK_LR_RANGE = {
    "stsb": (5e-5, 5e-3),
    "cola": (3e-5, 2e-3),
    "rte":  (3e-5, 3e-3),
    "mrpc": (1e-4, 5e-3),
    "sst2": (5e-5, 5e-3),
    "qqp":  (5e-5, 5e-3),
    "mnli": (5e-5, 5e-3),
    "qnli": (5e-5, 5e-3),
    "wnli": (5e-5, 2e-3),
}

TASK_EPOCH_RANGE = {
    "stsb": (5, 40),
    "cola": (10, 40),
    "rte":  (20, 120),
    "mrpc": (10, 35),
    "sst2": (3, 15),     # large dataset (~67K) — fewer epochs needed
    "qqp":  (3, 10),     # very large (~364K)
    "mnli": (3, 10),     # very large (~393K)
    "qnli": (3, 15),     # large (~105K)
    "wnli": (20, 120),   # tiny dataset (~635) — needs many epochs like RTE
}

# Batch sizes to search — smaller = more optimizer steps (critical for small datasets)
TASK_BATCH_CHOICES = {
    "stsb": [16, 32, 64],
    "cola": [32, 64, 128],
    "rte":  [8, 16, 32, 64],
    "mrpc": [64, 128],
    "sst2": [32, 64, 128],
    "qqp":  [64, 128],
    "mnli": [64, 128],
    "qnli": [64, 128],
    "wnli": [8, 16, 32],   # very small dataset — small batches
}

# C1+C2+C3 search ranges — adjusted for ~3.9x fewer params:
# higher LR ceiling (fewer params = less overfitting risk),
# more epochs (fewer params = slower learning),
# smaller batch sizes (more gradient updates compensate for fewer params)
C3_TASK_LR_RANGE = {
    "stsb": (5e-5, 5e-3),
    "cola": (5e-5, 3e-3),
    "rte":  (5e-5, 5e-3),
    "mrpc": (1e-4, 8e-3),
    "sst2": (1e-4, 8e-3),
    "qqp":  (5e-5, 5e-3),
    "mnli": (5e-5, 5e-3),
    "qnli": (5e-5, 5e-3),
    "wnli": (5e-5, 5e-3),
}

C3_TASK_EPOCH_RANGE = {
    "stsb": (10, 60),
    "cola": (15, 50),
    "rte":  (30, 160),
    "mrpc": (15, 50),
    "sst2": (5, 25),
    "qqp":  (3, 15),
    "mnli": (3, 15),
    "qnli": (3, 20),
    "wnli": (30, 160),
}

C3_TASK_BATCH_CHOICES = {
    "stsb": [16, 32, 64],
    "cola": [32, 64, 128],
    "rte":  [8, 16, 32],
    "mrpc": [32, 64, 128],
    "sst2": [32, 64, 128],
    "qqp":  [64, 128],
    "mnli": [64, 128],
    "qnli": [64, 128],
    "wnli": [8, 16, 32],
}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def free_memory():
    gc.collect()
    torch.cuda.empty_cache()


def compute_metrics(eval_pred, task: str):
    predictions, labels = eval_pred
    if task != "stsb":
        predictions = np.argmax(predictions, axis=1)
    if task == "cola":
        return {"matthews_correlation": matthews_corrcoef(labels, predictions)}
    elif task == "stsb":
        p = pearsonr(labels, predictions)[0]
        s = spearmanr(labels, predictions)[0]
        return {
            "pearson": p,
            "spearmanr": s,
            "combined_score": (p + s) / 2,
        }
    else:
        return {"accuracy": accuracy_score(labels, predictions)}


TASK_SENTENCE_KEYS = {
    "cola": ("sentence", None),
    "sst2": ("sentence", None),
    "mrpc": ("sentence1", "sentence2"),
    "stsb": ("sentence1", "sentence2"),
    "rte":  ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
    "qqp":  ("question1", "question2"),
    "qnli": ("question", "sentence"),
    "mnli": ("premise", "hypothesis"),
}


def tokenize_function(examples, tokenizer, task: str):
    key1, key2 = TASK_SENTENCE_KEYS[task]
    if key2 is not None:
        result = tokenizer(
            examples[key1], examples[key2],
            padding="max_length", truncation=True, max_length=MAX_LENGTH,
        )
    else:
        result = tokenizer(
            examples[key1],
            padding="max_length", truncation=True, max_length=MAX_LENGTH,
        )
    if "label" in examples:
        result["labels"] = examples["label"]
    return result


TASK_NUM_LABELS = {"stsb": 1, "mnli": 3}


def initialize_model(task: str, seed: int):
    set_seed(seed)
    num_labels = TASK_NUM_LABELS.get(task, 2)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=num_labels)
    with torch.no_grad():
        for param in model.parameters():
            param.add_(torch.randn_like(param) * 1e-5)
    return model


def make_compound_config(adapter_cfg: dict, task: str) -> CompoundConfig:
    return CompoundConfig(
        r=adapter_cfg["r"],
        compound_pattern=adapter_cfg["compound_pattern"],
        compound_type="comp",
        block_share=False,
        use_orthogonal=True,
        num_adapters=adapter_cfg["num_adapters"],
        adapter_multiplicative=adapter_cfg["adapter_multiplicative"],
        vqc_adapter=False,
        vqc_adapter_type=None,
        use_scaling=False,
        use_offset_blocks=adapter_cfg["use_offset_blocks"],
        task_type=TaskType.SEQ_CLS,
        target_modules=adapter_cfg["target_modules"],
        rotation_mode=adapter_cfg.get("rotation_mode", "right"),
        offset_type=adapter_cfg.get("offset_type", "circular"),
    )


# ---------------------------------------------------------------------------
# Optuna pruning callback for HuggingFace Trainer
# ---------------------------------------------------------------------------
class OptunaPruningCallback(TrainerCallback):
    """Report eval metric to Optuna after each evaluation; prune bad trials."""

    def __init__(self, trial, task):
        self.trial = trial
        self.task = task
        self.eval_count = 0

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is None:
            return

        if self.task == "cola":
            value = metrics.get("eval_matthews_correlation", 0.0)
        elif self.task == "stsb":
            value = metrics.get("eval_combined_score", 0.0)
        else:
            value = metrics.get("eval_accuracy", 0.0)

        self.eval_count += 1
        self.trial.report(value, self.eval_count)

        if self.trial.should_prune():
            raise optuna.TrialPruned()


# ---------------------------------------------------------------------------
# Single training run
# ---------------------------------------------------------------------------
def run_trial(base_model, tokenizer, tokenized_train, tokenized_val,
              data_collator, task, adapter_cfg, hyperparams, seed,
              trial=None):
    """Run one training trial. Returns (best_metric_pct, trainable_params)."""
    set_seed(seed)
    model = copy.deepcopy(base_model)
    peft_cfg = make_compound_config(adapter_cfg, task)
    model = get_peft_model(model, peft_cfg)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    metric_name, greater_is_better = TASK_METRIC[task]

    batch_size = hyperparams["per_device_train_batch_size"]
    # No grad accumulation: batch_size IS the effective batch.
    # Smaller batch = more optimizer steps per epoch (key for RTE).
    grad_accum = 1

    # Eval frequency: ~20 evals per run. Compute total steps estimate.
    n_train = len(tokenized_train)
    steps_per_epoch = max(1, n_train // (batch_size * grad_accum))
    total_steps = steps_per_epoch * hyperparams["num_train_epochs"]
    eval_steps = max(10, total_steps // 20)

    with tempfile.TemporaryDirectory() as tmp_dir:
        training_args = TrainingArguments(
            output_dir=tmp_dir,
            evaluation_strategy="steps",
            save_strategy="steps",
            eval_steps=eval_steps,
            save_steps=eval_steps,
            # DeBERTa-v2/v3 attention masking overflows in fp16/bf16 with transformers 4.36
            fp16=False,
            dataloader_num_workers=4,
            group_by_length=True,
            disable_tqdm=True,
            report_to="none",
            logging_steps=eval_steps,
            lr_scheduler_type=hyperparams["lr_scheduler_type"],
            metric_for_best_model=metric_name,
            greater_is_better=greater_is_better,
            load_best_model_at_end=True,
            warmup_ratio=hyperparams["warmup_ratio"],
            weight_decay=hyperparams["weight_decay"],
            label_smoothing_factor=0.0 if task == "stsb" else hyperparams.get("label_smoothing_factor", 0.01),
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            per_device_eval_batch_size=256,
            num_train_epochs=hyperparams["num_train_epochs"],
            learning_rate=hyperparams["learning_rate"],
            seed=seed,
        )

        callbacks = []
        if trial is not None:
            callbacks.append(OptunaPruningCallback(trial, task))

        class BestMetricTrainer(Trainer):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.best_metric_value = float("-inf")

            def log(self, logs, start_time=None):
                super().log(logs, start_time)
                if task == "cola":
                    cur = logs.get("eval_matthews_correlation", float("-inf"))
                elif task == "stsb":
                    cur = logs.get("eval_combined_score", float("-inf"))
                else:
                    cur = logs.get("eval_accuracy", float("-inf"))
                if cur > self.best_metric_value:
                    self.best_metric_value = cur

        trainer = BestMetricTrainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_val,
            compute_metrics=lambda ep: compute_metrics(ep, task),
            data_collator=data_collator,
            callbacks=callbacks,
        )

        trainer.train()
        best_metric = trainer.best_metric_value

    del model, trainer
    free_memory()

    score_pct = best_metric * 100
    return score_pct, trainable_params


# ---------------------------------------------------------------------------
# Optuna objective
# ---------------------------------------------------------------------------
def create_objective(base_model, tokenizer, tokenized_train, tokenized_val,
                     data_collator, task, adapter_config_names, use_c3_spaces=False):
    """Create the Optuna objective function."""

    if use_c3_spaces:
        lr_lo, lr_hi = C3_TASK_LR_RANGE[task]
        ep_lo, ep_hi = C3_TASK_EPOCH_RANGE[task]
        batch_choices = C3_TASK_BATCH_CHOICES[task]
    else:
        lr_lo, lr_hi = TASK_LR_RANGE[task]
        ep_lo, ep_hi = TASK_EPOCH_RANGE[task]
        batch_choices = TASK_BATCH_CHOICES[task]

    def objective(trial):
        # --- Sample adapter config ---
        config_name = trial.suggest_categorical("adapter_config", adapter_config_names)
        adapter_cfg = ADAPTER_CONFIGS[config_name]

        # --- Sample training hyperparameters ---
        hyperparams = {
            "learning_rate":              trial.suggest_float("learning_rate", lr_lo, lr_hi, log=True),
            "weight_decay":              trial.suggest_float("weight_decay", 0.0, 0.1),
            "warmup_ratio":              trial.suggest_float("warmup_ratio", 0.0, 0.2),
            "num_train_epochs":          trial.suggest_int("num_train_epochs", ep_lo, ep_hi),
            "lr_scheduler_type":         trial.suggest_categorical("lr_scheduler_type",
                                                                    ["cosine", "cosine_with_restarts"]),
            "per_device_train_batch_size": trial.suggest_categorical("batch_size", batch_choices),
            "label_smoothing_factor":    trial.suggest_categorical("label_smoothing", [0.0, 0.01]),
        }

        seed = 42  # Fixed for HPO; validate with multiple seeds later

        logger.info(
            f"Trial {trial.number}: {config_name} | "
            f"lr={hyperparams['learning_rate']:.2e} bs={hyperparams['per_device_train_batch_size']} "
            f"ep={hyperparams['num_train_epochs']} wd={hyperparams['weight_decay']:.4f} "
            f"warm={hyperparams['warmup_ratio']:.3f} sched={hyperparams['lr_scheduler_type']}"
        )

        try:
            score, params = run_trial(
                base_model, tokenizer, tokenized_train, tokenized_val,
                data_collator, task, adapter_cfg, hyperparams, seed,
                trial=trial,
            )
        except optuna.TrialPruned:
            raise
        except torch.cuda.OutOfMemoryError:
            logger.warning(f"Trial {trial.number}: OOM — pruning")
            free_memory()
            raise optuna.TrialPruned()
        except Exception as e:
            logger.warning(f"Trial {trial.number} failed: {e}")
            raise optuna.TrialPruned()

        logger.info(f"Trial {trial.number}: score={score:.2f}% params={params:,}")

        trial.set_user_attr("params", params)
        trial.set_user_attr("config_name", config_name)

        return score

    return objective


# ---------------------------------------------------------------------------
# Validation: re-run top configs with 3 seeds
# ---------------------------------------------------------------------------
def validate_best(study, base_model, tokenizer, tokenized_train, tokenized_val,
                  data_collator, task, n_configs=3, seeds=(42, 123, 456)):
    """Validate top-N distinct configs from the study with multiple seeds."""

    completed = [t for t in study.trials if t.value is not None]
    sorted_trials = sorted(completed, key=lambda t: t.value, reverse=True)

    # Deduplicate by (config, rounded LR, batch, epochs)
    seen = set()
    top_trials = []
    for t in sorted_trials:
        key = (
            t.params.get("adapter_config"),
            round(t.params.get("learning_rate", 0), 6),
            t.params.get("batch_size"),
            t.params.get("num_train_epochs"),
        )
        if key not in seen:
            seen.add(key)
            top_trials.append(t)
        if len(top_trials) >= n_configs:
            break

    results = []
    for rank, trial in enumerate(top_trials, 1):
        config_name = trial.params["adapter_config"]
        adapter_cfg = ADAPTER_CONFIGS[config_name]
        hyperparams = {
            "learning_rate":              trial.params["learning_rate"],
            "weight_decay":              trial.params["weight_decay"],
            "warmup_ratio":              trial.params["warmup_ratio"],
            "num_train_epochs":          trial.params["num_train_epochs"],
            "lr_scheduler_type":         trial.params["lr_scheduler_type"],
            "per_device_train_batch_size": trial.params["batch_size"],
            "label_smoothing_factor":    trial.params.get("label_smoothing", 0.01),
        }

        logger.info(f"\n{'='*60}")
        logger.info(f"Validating rank #{rank}: {config_name} (HPO score={trial.value:.2f}%)")
        logger.info(
            f"  lr={hyperparams['learning_rate']:.2e} bs={hyperparams['per_device_train_batch_size']} "
            f"ep={hyperparams['num_train_epochs']} wd={hyperparams['weight_decay']:.4f} "
            f"warm={hyperparams['warmup_ratio']:.3f} sched={hyperparams['lr_scheduler_type']}"
        )

        seed_scores = []
        for seed in seeds:
            logger.info(f"  Seed {seed}...")
            score, params = run_trial(
                base_model, tokenizer, tokenized_train, tokenized_val,
                data_collator, task, adapter_cfg, hyperparams, seed,
            )
            seed_scores.append(score)
            logger.info(f"  Seed {seed}: {score:.2f}%")

            results.append(dict(
                rank=rank, config_name=config_name, seed=seed,
                score=score, params=params, **hyperparams,
            ))

        mean_s = np.mean(seed_scores)
        std_s = np.std(seed_scores)
        logger.info(f"  → Mean: {mean_s:.2f}% ± {std_s:.2f}%")

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Optuna HPO for compound adapters on GLUE")
    parser.add_argument("--task", type=str, required=True,
                        choices=["mrpc", "cola", "stsb", "rte",
                                 "sst2", "qqp", "mnli", "qnli", "wnli"])
    parser.add_argument("--n-trials", type=int, default=80,
                        help="Number of Optuna trials for HPO")
    parser.add_argument("--validate-only", action="store_true",
                        help="Skip HPO, just validate best from previous study")
    parser.add_argument("--n-validate", type=int, default=3,
                        help="Number of top configs to validate with 3 seeds")
    parser.add_argument("--skip-validation", action="store_true",
                        help="Skip validation phase (run HPO only)")
    parser.add_argument("--configs", type=str, nargs="+", default=None,
                        help="Adapter configs to include in the search (default: all C2 configs)")
    parser.add_argument("--c3", action="store_true",
                        help="Use C1+C2+C3 configs with C3-optimized search spaces")
    parser.add_argument("--study-name", type=str, default=None,
                        help="Optuna study name (default: compound_hpo_<task>)")
    args = parser.parse_args()

    task = args.task

    # Select configs: --c3 flag auto-selects C3 configs and search spaces
    if args.configs is not None:
        config_names = args.configs
    elif args.c3:
        config_names = C3_CONFIG_NAMES
    else:
        config_names = C2_CONFIG_NAMES

    use_c3_spaces = args.c3

    study_name = args.study_name or (f"compound_hpo_{task}_c3" if args.c3 else f"compound_hpo_{task}")
    storage = f"sqlite:///optuna_studies/{study_name}.db"

    os.makedirs("optuna_studies", exist_ok=True)

    logger.info(f"Task: {task} | Configs: {config_names} | Trials: {args.n_trials} | C3: {args.c3}")
    logger.info(f"Study: {study_name} | Storage: {storage}")

    # Load data and base model once
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    dataset = load_dataset("glue", task)
    tok_ds = dataset.map(
        lambda ex: tokenize_function(ex, tokenizer, task),
        batched=True,
        remove_columns=dataset["train"].column_names,
    )
    tokenized_train = tok_ds["train"]
    val_split = "validation_matched" if task == "mnli" else "validation"
    tokenized_val = tok_ds[val_split]
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    base_model = initialize_model(task, seed=42)

    # Create or load study (auto-resumes from SQLite)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,   # Don't prune first 5 trials
            n_warmup_steps=3,     # Don't prune before 3 eval steps
        ),
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    if not args.validate_only:
        # ---- HPO phase ----
        objective = create_objective(
            base_model, tokenizer, tokenized_train, tokenized_val,
            data_collator, task, config_names, use_c3_spaces=use_c3_spaces,
        )

        already_done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        remaining = max(0, args.n_trials - already_done)
        if remaining > 0:
            logger.info(f"Running {remaining} new trials ({already_done} already completed)")
            study.optimize(objective, n_trials=remaining)
        else:
            logger.info(f"Study already has {already_done} completed trials (>= {args.n_trials})")

        # Print HPO summary
        completed = [t for t in study.trials if t.value is not None]
        sorted_trials = sorted(completed, key=lambda t: t.value, reverse=True)

        logger.info("\n" + "=" * 80)
        logger.info(f"HPO COMPLETE — {len(completed)} completed trials. Top 10:")
        logger.info("=" * 80)
        for i, t in enumerate(sorted_trials[:10], 1):
            cfg = t.params.get("adapter_config", "?")
            lr = t.params.get("learning_rate", 0)
            bs = t.params.get("batch_size", 0)
            ep = t.params.get("num_train_epochs", 0)
            wd = t.params.get("weight_decay", 0)
            warm = t.params.get("warmup_ratio", 0)
            sched = t.params.get("lr_scheduler_type", "?")
            logger.info(
                f"  #{i}: {t.value:.2f}% | {cfg} | "
                f"lr={lr:.2e} bs={bs} ep={ep} wd={wd:.4f} warm={warm:.3f} {sched}"
            )

        # Save top trials to JSON for reference
        best_params_path = f"optuna_studies/{study_name}_best_params.json"
        best_data = []
        for t in sorted_trials[:10]:
            best_data.append({
                "trial": t.number,
                "score": t.value,
                "params": t.params,
                "user_attrs": t.user_attrs,
            })
        with open(best_params_path, "w") as f:
            json.dump(best_data, f, indent=2)
        logger.info(f"Best params saved to {best_params_path}")

    # ---- Validation phase ----
    if args.skip_validation:
        logger.info("Skipping validation (--skip-validation). Run with --validate-only later.")
    else:
        completed = [t for t in study.trials if t.value is not None]
        if not completed:
            logger.error("No completed trials — nothing to validate. Check errors above.")
            del base_model
            free_memory()
            return

        logger.info("\n" + "=" * 80)
        logger.info(f"VALIDATION — Top {args.n_validate} configs × 3 seeds")
        logger.info("=" * 80)

        val_df = validate_best(
            study, base_model, tokenizer, tokenized_train, tokenized_val,
            data_collator, task, n_configs=args.n_validate,
        )

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        val_path = f"optuna_studies/{study_name}_validation_{timestamp}.csv"
        val_df.to_csv(val_path, index=False)
        logger.info(f"Validation results saved to {val_path}")

        # Final summary table
        summary = val_df.groupby(["rank", "config_name"]).agg(
            mean_score=("score", "mean"),
            std_score=("score", "std"),
            params=("params", "first"),
        ).reset_index()

        print("\n" + "=" * 80)
        print(f"FINAL VALIDATION SUMMARY — {task.upper()}")
        paper_baselines = {
            'rte': 84.03, 'mrpc': 89.95, 'cola': 68.04, 'stsb': 91.04,
            'sst2': None, 'qqp': None, 'mnli': None, 'qnli': None, 'wnli': None,
        }
        baseline = paper_baselines.get(task)
        print(f"Paper QuIC baseline: {baseline}%" if baseline else "Paper QuIC baseline: N/A")
        print("=" * 80)
        print(summary.to_string(index=False))
        print("=" * 80)

    del base_model
    free_memory()


if __name__ == "__main__":
    main()
