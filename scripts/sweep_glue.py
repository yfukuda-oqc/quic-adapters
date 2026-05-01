"""
All-tasks GLUE sweep with best configs from H1-H8 experiments.

Modes:
  QUICK_MODE=1  — 1 epoch, 1 seed, fast sanity check that all 4 tasks complete
  QUICK_MODE=0  — full training, 3 seeds, real results for the paper

Configs tested:
  baseline:       C1+C2, r=3, 1 adapter, base modules (~36K params)
  H1_more_modules: C1+C2, r=3, 1 adapter, +intermediate.dense (~106K params)
  H3_offset_4x:   C1+C2, r=3, 4 adapters, offset blocks (~141K params)
  H6_offset_wide:  C1+C2, r=3, 4 adapters, offset + wide modules (~350K params)

Results saved to glue_all_tasks_results_<timestamp>.csv
"""

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import copy
import gc
import logging
import tempfile
from datetime import datetime
from math import log10

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, matthews_corrcoef
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from peft import CompoundConfig, TaskType, get_peft_model
from experiment_utils import IncrementalResults

# ---------------------------------------------------------------------------
# Mode: set QUICK_MODE=1 env var for sanity check, 0 for full run
# ---------------------------------------------------------------------------
QUICK_MODE = int(os.environ.get("QUICK_MODE", "0"))

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_NAME = "microsoft/deberta-v3-base"
MAX_LENGTH = 128

if QUICK_MODE:
    TASK_HPARAMS = {
        "stsb": {"num_train_epochs": 1, "learning_rate": 5e-3},
        "cola": {"num_train_epochs": 1, "learning_rate": 4e-4},
        "rte":  {"num_train_epochs": 1, "learning_rate": 3e-4},
        "mrpc": {"num_train_epochs": 1, "learning_rate": 9e-4},
    }
    ALL_SEEDS = [42]
else:
    TASK_HPARAMS = {
        "stsb": {"num_train_epochs": 8,  "learning_rate": 5e-3},
        "cola": {"num_train_epochs": 10, "learning_rate": 4e-4},
        "rte":  {"num_train_epochs": 40, "learning_rate": 3e-4},
        "mrpc": {"num_train_epochs": 20, "learning_rate": 9e-4},
    }
    ALL_SEEDS = [42, 123, 456]

TASK_METRIC = {
    "stsb": ("eval_pearson",             True),
    "cola": ("eval_matthews_correlation", True),
    "rte":  ("eval_accuracy",            True),
    "mrpc": ("eval_accuracy",            True),
}

# Faster: batch=256 directly, no grad accumulation (was 128x2 before)
BASE_BATCH   = int(os.environ.get("GLUE_SWEEP_BATCH_SIZE", 256))
BASE_ACCUM   = int(os.environ.get("GLUE_SWEEP_GRAD_ACCUM", 1))
BASE_EVAL_BS = int(os.environ.get("GLUE_SWEEP_EVAL_BATCH", 512))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("glue_all_tasks")

# ---------------------------------------------------------------------------
# Experiment definitions — best configs on ALL 4 tasks
# ---------------------------------------------------------------------------
BASE_MODULES = ["query_proj", "key_proj", "value_proj", "output.dense"]
WIDE_MODULES = ["query_proj", "key_proj", "value_proj", "output.dense", "intermediate.dense"]
ALL_TASKS    = ["mrpc", "cola", "stsb", "rte"]

EXPERIMENTS = [
    {
        "name": "baseline",
        "tasks": ALL_TASKS,
        "seeds": ALL_SEEDS,
        "compound_kwargs": dict(compound_pattern=["comp_1", "comp_2"], num_adapters=1, r=3,
                                use_scaling=False, adapter_multiplicative=True, use_offset_blocks=False),
        "target_modules": BASE_MODULES,
    },
    {
        "name": "H1_more_modules",
        "tasks": ALL_TASKS,
        "seeds": ALL_SEEDS,
        "compound_kwargs": dict(compound_pattern=["comp_1", "comp_2"], num_adapters=1, r=3,
                                use_scaling=False, adapter_multiplicative=True, use_offset_blocks=False),
        "target_modules": WIDE_MODULES,
    },
    {
        "name": "H3_offset_4x",
        "tasks": ALL_TASKS,
        "seeds": ALL_SEEDS,
        "compound_kwargs": dict(compound_pattern=["comp_1", "comp_2"], num_adapters=4, r=3,
                                use_scaling=False, adapter_multiplicative=True, use_offset_blocks=True),
        "target_modules": BASE_MODULES,
    },
    {
        "name": "H6_offset_wide",
        "tasks": ALL_TASKS,
        "seeds": ALL_SEEDS,
        "compound_kwargs": dict(compound_pattern=["comp_1", "comp_2"], num_adapters=4, r=3,
                                use_scaling=False, adapter_multiplicative=True, use_offset_blocks=True),
        "target_modules": WIDE_MODULES,
    },
]


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def set_seed(seed: int):
    import random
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
        return {
            "pearson":   pearsonr(labels, predictions)[0],
            "spearmanr": spearmanr(labels, predictions)[0],
        }
    else:
        return {"accuracy": accuracy_score(labels, predictions)}


def tokenize_function(examples, tokenizer, task: str):
    if task in ("rte", "mrpc", "stsb"):
        result = tokenizer(
            examples["sentence1"],
            examples["sentence2"],
            padding="max_length", truncation=True, max_length=MAX_LENGTH,
        )
    elif task == "cola":
        result = tokenizer(
            examples["sentence"],
            padding="max_length", truncation=True, max_length=MAX_LENGTH,
        )
    else:
        raise ValueError(f"Unsupported task: {task}")
    if "label" in examples:
        result["labels"] = examples["label"]
    return result


def initialize_model(task: str, seed: int):
    set_seed(seed)
    num_labels = 1 if task == "stsb" else 2
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=num_labels)
    with torch.no_grad():
        for param in model.parameters():
            param.add_(torch.randn_like(param) * 1e-5)
    return model


def get_training_args(task: str, tmp_dir: str, seed: int,
                      task_hparam_overrides: dict = None,
                      training_overrides: dict = None):
    hp = {**TASK_HPARAMS[task]}
    if task_hparam_overrides and task in task_hparam_overrides:
        hp.update(task_hparam_overrides[task])

    metric_name, greater_is_better = TASK_METRIC[task]

    eval_steps = 10 if QUICK_MODE else 50

    base = dict(
        output_dir=tmp_dir,
        evaluation_strategy="steps",
        save_strategy="steps",
        eval_steps=eval_steps,
        save_steps=eval_steps,
        fp16=False,
        dataloader_num_workers=0,
        group_by_length=True,
        disable_tqdm=False,
        report_to="none",
        logging_steps=10,
        lr_scheduler_type="cosine_with_restarts",
        metric_for_best_model=metric_name,
        greater_is_better=greater_is_better,
        load_best_model_at_end=True,
        warmup_ratio=0.06,
        weight_decay=0.05,
        label_smoothing_factor=0.0 if task == "stsb" else 0.01,
        per_device_train_batch_size=BASE_BATCH,
        gradient_accumulation_steps=BASE_ACCUM,
        per_device_eval_batch_size=BASE_EVAL_BS,
        num_train_epochs=hp["num_train_epochs"],
        learning_rate=hp["learning_rate"],
        seed=seed,
    )
    if training_overrides:
        base.update(training_overrides)
    return TrainingArguments(**base)


def make_compound_config(exp: dict, task: str) -> CompoundConfig:
    kw = exp["compound_kwargs"]
    return CompoundConfig(
        r=kw["r"],
        compound_pattern=kw["compound_pattern"],
        compound_type="comp",
        block_share=False,
        use_orthogonal=True,
        num_adapters=kw["num_adapters"],
        adapter_multiplicative=kw.get("adapter_multiplicative", True),
        vqc_adapter=False,
        vqc_adapter_type=None,
        use_scaling=kw.get("use_scaling", False),
        use_offset_blocks=kw.get("use_offset_blocks", False),
        task_type=TaskType.SEQ_CLS,
        target_modules=exp["target_modules"],
    )


def pareto_score(accuracy: float, params: int) -> float:
    params_k = params / 1000.0
    if params_k <= 1:
        return float("nan")
    return (accuracy - 44.01) / log10(params_k)


def extract_metric(task: str, best_metric_raw: float, eval_results: dict) -> tuple:
    """Returns (final_acc, best_acc) both scaled to [0..100]."""
    if task == "cola":
        final = eval_results.get("eval_matthews_correlation", 0.0) * 100
    elif task == "stsb":
        p = eval_results.get("eval_pearson", 0.0)
        s = eval_results.get("eval_spearmanr", 0.0)
        final = (p + s) / 2 * 100
    else:
        final = eval_results.get("eval_accuracy", 0.0) * 100
    best = best_metric_raw * 100
    return final, best


# ---------------------------------------------------------------------------
# Single run
# ---------------------------------------------------------------------------
def run_single(base_model, tokenizer, tokenized_train, tokenized_val,
               data_collator, task: str, peft_config, seed: int,
               task_hparam_overrides: dict = None,
               training_overrides: dict = None):
    set_seed(seed)
    model = copy.deepcopy(base_model)
    model = get_peft_model(model, peft_config)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  Trainable parameters: {trainable_params:,}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        training_args = get_training_args(
            task, tmp_dir, seed,
            task_hparam_overrides=task_hparam_overrides,
            training_overrides=training_overrides,
        )

        class BestMetricTrainer(Trainer):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.best_metric = float("-inf")

            def log(self, logs, start_time=None):
                super().log(logs, start_time)
                if task == "cola":
                    cur = logs.get("eval_matthews_correlation", float("-inf"))
                elif task == "stsb":
                    p = logs.get("eval_pearson", float("-inf"))
                    s = logs.get("eval_spearmanr", float("-inf"))
                    cur = (p + s) / 2 if p != float("-inf") else float("-inf")
                else:
                    cur = logs.get("eval_accuracy", float("-inf"))
                if cur > self.best_metric:
                    self.best_metric = cur

        trainer = BestMetricTrainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_val,
            compute_metrics=lambda ep: compute_metrics(ep, task),
            data_collator=data_collator,
        )

        trainer.train()
        final_eval = trainer.evaluate()
        final_acc, best_acc = extract_metric(task, trainer.best_metric, final_eval)

    del model, trainer
    free_memory()
    return final_acc, best_acc, trainable_params


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    mode_tag = "quick" if QUICK_MODE else "full"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = f"glue_all_tasks_{mode_tag}_results_{timestamp}.csv"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    logger.info(f"MODE: {'QUICK (1 epoch, 1 seed)' if QUICK_MODE else 'FULL (all epochs, 3 seeds)'}")
    logger.info(f"Batch size: {BASE_BATCH}, Grad accum: {BASE_ACCUM}, Effective batch: {BASE_BATCH * BASE_ACCUM}")

    # Group runs by task so we load each dataset/base-model once
    task_runs: dict[str, list] = {}
    for exp in EXPERIMENTS:
        for task in exp["tasks"]:
            for seed in exp["seeds"]:
                task_runs.setdefault(task, []).append((exp, seed))

    total_runs = sum(len(runs) for runs in task_runs.values())
    logger.info(f"Total runs: {total_runs}")

    # Incremental results for resume support
    incr_results = IncrementalResults(
        f"results/glue_all_tasks_{mode_tag}_results.json",
        metadata={"model": MODEL_NAME, "mode": mode_tag},
    )

    all_rows = []

    for task, runs in task_runs.items():
        logger.info("=" * 60)
        logger.info(f"TASK: {task}")
        logger.info("=" * 60)

        dataset = load_dataset("glue", task)
        tok_ds = dataset.map(
            lambda ex: tokenize_function(ex, tokenizer, task),
            batched=True,
            remove_columns=dataset["train"].column_names,
        )
        tokenized_train = tok_ds["train"]
        tokenized_val = tok_ds["validation"]
        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
        base_model = initialize_model(task, seed=42)

        for exp, seed in runs:
            exp_name = exp["name"]
            resume_key = f"{exp_name}_seed{seed}"
            if incr_results.has_result(resume_key, task):
                logger.info(f"Skipping {exp_name}/{task}/seed={seed} — already done")
                continue

            logger.info(f">> {task} | {exp_name} | seed={seed}")

            peft_cfg = make_compound_config(exp, task)
            final_acc, best_acc, params = run_single(
                base_model, tokenizer,
                tokenized_train, tokenized_val, data_collator,
                task, peft_cfg, seed,
                task_hparam_overrides=exp.get("task_hparam_overrides"),
                training_overrides=exp.get("training_overrides"),
            )
            ps = pareto_score(best_acc, params)
            kw = exp["compound_kwargs"]
            row = dict(
                task=task,
                exp_name=exp_name,
                compound_pattern="-".join(kw["compound_pattern"]),
                num_adapters=kw["num_adapters"],
                r=kw["r"],
                adapter_multiplicative=kw.get("adapter_multiplicative", True),
                use_offset_blocks=kw.get("use_offset_blocks", False),
                target_modules="+".join(exp["target_modules"]),
                params=params,
                seed=seed,
                final_accuracy=final_acc,
                best_accuracy=best_acc,
                pareto_score=ps,
            )
            all_rows.append(row)
            logger.info(
                f"   final={final_acc:.2f}  best={best_acc:.2f}  "
                f"params={params:,}  pareto={ps:.4f}"
            )

            # Save incrementally (JSON for resume support)
            incr_results.add(resume_key, task, {
                "exp_name": exp_name,
                "final_accuracy": final_acc,
                "best_accuracy": best_acc,
                "params": params,
                "pareto_score": ps,
                "seed": seed,
            })

            # Save incrementally (CSV for analysis)
            pd.DataFrame(all_rows).to_csv(csv_path, index=False)

        del base_model
        free_memory()

    # Final summary
    df = pd.DataFrame(all_rows)
    df.to_csv(csv_path, index=False)
    logger.info(f"\nResults saved to {csv_path}")

    print("\n" + "=" * 100)
    print(f"ALL-TASKS {mode_tag.upper()} SUMMARY (best_accuracy, mean over seeds)")
    print("=" * 100)
    summary = (
        df.groupby(["task", "exp_name"])
        .agg(
            mean_best=("best_accuracy", "mean"),
            std_best=("best_accuracy", "std"),
            mean_final=("final_accuracy", "mean"),
            mean_pareto=("pareto_score", "mean"),
            params=("params", "first"),
            n_seeds=("seed", "count"),
        )
        .reset_index()
        .sort_values(["task", "exp_name"])
    )
    print(summary.to_string(index=False))
    print("=" * 100)


if __name__ == "__main__":
    main()
