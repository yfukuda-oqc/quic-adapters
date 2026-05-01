
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)
from datasets import load_dataset
from peft import get_peft_model, CompoundConfig, TaskType, PeftModel
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from scipy.stats import pearsonr, spearmanr
import numpy as np
import tempfile
import logging
import random
from datasets import Dataset, DatasetDict
import pandas as pd
import os
from datetime import datetime
import importlib
import gc
import copy
import time
import os


def generate_unique_seed():
    return (
        int(time.time() * 1000) & 0xFFFFFFFF
    )  # Use current time in milliseconds, masked to 32 bits


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def free_memory():
    gc.collect()
    torch.cuda.empty_cache()


def analyze_model_parameters(model):
    layer_averages = {}
    for name, param in model.named_parameters():
        # if param.requires_grad:
        layer_name = ".".join(name.split(".")[:5])  # Get the top-level layer name
        if layer_name not in layer_averages:
            layer_averages[layer_name] = []
        layer_averages[layer_name].append(param.data.mean().item())

    for layer_name, values in layer_averages.items():
        layer_averages[layer_name] = np.mean(values)

    return layer_averages


def reload_peft():
    import peft

    importlib.reload(peft)


def load_glue_dataset(task, debug=False, debug_sample_size=16):
    dataset = load_dataset("glue", task)
    if debug:
        for split in dataset.keys():
            dataset[split] = dataset[split].select(
                range(min(len(dataset[split]), debug_sample_size))
            )
    return dataset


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
        }
    elif task in ["mrpc", "qqp"]:
        return {
            "accuracy": accuracy_score(labels, predictions),
            "f1": f1_score(labels, predictions),
        }
    else:
        return {"accuracy": accuracy_score(labels, predictions)}


def tokenize_function(examples, tokenizer, task, max_length):
    if task in ["mnli", "qnli", "qqp", "rte", "mrpc", "stsb"]:
        result = tokenizer(
            examples["premise" if task == "mnli" else "sentence1"],
            examples["hypothesis" if task == "mnli" else "sentence2"],
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )
    elif task in ["sst2", "cola"]:
        result = tokenizer(
            examples["sentence"],
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )
    else:
        raise ValueError(f"Unsupported task: {task}")

    if "label" in examples:
        result["labels"] = examples["label"]
    return result


def get_training_args(task, debug=False, tmp_dir=None, seed=None, hyperparams=None):
    common_args = {
        "output_dir": tmp_dir,
        "evaluation_strategy": "steps",
        "save_strategy": "steps",
        "eval_steps": 100 if debug else 100,
        "save_steps": 100,
        "fp16": False,
        "dataloader_num_workers": 0,
        "group_by_length": True,
        "disable_tqdm": False,
        "report_to": "none",
        "logging_steps": 10,
        "lr_scheduler_type": "cosine",
        "metric_for_best_model": "eval_loss",
        "load_best_model_at_end": True,
        "warmup_ratio": 0.06,
        "weight_decay": 0.01,
        "per_device_train_batch_size": 256,
        "per_device_eval_batch_size": 512,
    }

    if debug:
        common_args.update(
            {
                "num_train_epochs": 20,
                "learning_rate": 8e-4,
            }
        )
    else:
        if hyperparams:
            common_args.update(hyperparams)
        else:
            common_args.update(
                {
                    "num_train_epochs": 20,
                    "learning_rate": 9e-4,
                }
            )

    common_args.update(
        {
            "seed": seed,
        }
    )
    return TrainingArguments(**common_args)


def get_compound_config(
    block_share,
    use_orthogonal,
    compound_pattern,
    compound_type,
    num_adapters,
    adapter_multiplicative,
    rank_options,
    vqc_adapter_options,
    vqc_adapter_type_options,
):
    return CompoundConfig(
        r=rank_options,
        compound_pattern=compound_pattern,
        compound_type=compound_type,
        block_share=block_share,
        use_orthogonal=use_orthogonal,
        num_adapters=num_adapters,
        adapter_multiplicative=adapter_multiplicative,
        vqc_adapter=vqc_adapter_options,
        vqc_adapter_type=vqc_adapter_type_options,
        task_type=TaskType.SEQ_CLS,
        target_modules=["query_proj", "key_proj", "value_proj", "output.dense"],
    )


def save_results(df, filename=None):
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"compound_adapter_results_{timestamp}.csv"
    df.to_csv(filename, index=False)
    print(f"Results saved to {filename}")


def load_results(filename):
    return pd.read_csv(filename)


def initialize_model(model_name, task, seed):
    set_seed(seed)
    num_labels = 3 if task == "mnli" else 1 if task == "stsb" else 2
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels
    )

    # Add small random noise to model parameters
    with torch.no_grad():
        for param in model.parameters():
            noise = torch.randn_like(param) * 1e-5  # Small noise
            param.add_(noise)

    return model


def run_experiment(
    base_model,
    tokenizer,
    dataset,
    task,
    block_share,
    use_orthogonal,
    compound_pattern,
    compound_type,
    num_adapters,
    adapter_multiplicative,
    rank_options,
    vqc_adapter_options,
    vqc_adapter_type_options,
    debug=False,
    seed=None,
    hyperparams=None,
):
    if seed is not None:
        set_seed(seed)

    with tempfile.TemporaryDirectory() as tmp_dir:
        max_length = 128

        tokenized_datasets = dataset.map(
            lambda examples: tokenize_function(examples, tokenizer, task, max_length),
            batched=True,
            remove_columns=dataset["train"].column_names,
        )

        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

        # Create a deep copy of the model for this experiment
        model = copy.deepcopy(base_model)

        peft_config = get_compound_config(
            block_share,
            use_orthogonal,
            compound_pattern,
            compound_type,
            num_adapters,
            adapter_multiplicative,
            rank_options,
            vqc_adapter_options,
            vqc_adapter_type_options,
        )
        model = get_peft_model(model, peft_config)

        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        training_args = get_training_args(task, debug, tmp_dir, seed, hyperparams)

        # Create a custom callback to track best metrics
        class BestMetricCallback(Trainer):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.best_metric = float("-inf")

            def log(self, logs, start_time=None):
                super().log(logs, start_time)

                # Get the current evaluation metric
                current_metric = None
                if task == "cola":
                    current_metric = logs.get(
                        "eval_matthews_correlation", float("-inf")
                    )
                elif task == "stsb":
                    pearson = logs.get("eval_pearson", float("-inf"))
                    spearman = logs.get("eval_spearmanr", float("-inf"))
                    current_metric = (pearson + spearman) / 2
                else:
                    current_metric = logs.get("eval_accuracy", float("-inf"))

                # Update best metric if current is better
                if current_metric is not None and current_metric > self.best_metric:
                    self.best_metric = current_metric

        trainer = BestMetricCallback(
            model=model,
            args=training_args,
            train_dataset=tokenized_datasets["train"],
            eval_dataset=tokenized_datasets[
                "validation_matched" if task == "mnli" else "validation"
            ],
            compute_metrics=lambda eval_pred: compute_metrics(eval_pred, task),
            data_collator=data_collator,
        )

        #   # Analyze parameters before training
        # initial_params = analyze_model_parameters(model)
        # logger.info("Initial average parameter values by layer:")
        # for layer, avg in initial_params.items():
        #     logger.info(f"{layer}: {avg:.6f}")
        logger.info(f"Number of trainable parameters = {trainable_params}")
        logger.info(
            f"Starting training for Compound adapter with block_share={block_share}, use_orthogonal={use_orthogonal}, compound_pattern={compound_pattern}, compound_type={compound_type}, num_adapters={num_adapters}, adapter_multiplicative={adapter_multiplicative}, rank_options={rank_options}, vqc_adapter_options={vqc_adapter_options}, vqc_adapter_type_options={vqc_adapter_type_options}"
        )
        trainer.train()
        logger.info("Completed training")

        # # Analyze parameters after training
        # final_params = analyze_model_parameters(model)
        # logger.info("Final average parameter values by layer:")
        # for layer, avg in final_params.items():
        #     logger.info(f"{layer}: {avg:.6f}")

        logger.info("Starting final evaluation")
        final_eval_results = trainer.evaluate()
        logger.info("Completed evaluation")

        # Convert best metric to accuracy format
        best_metric = trainer.best_metric
        if task == "cola":
            best_acc = best_metric * 100
        elif task == "stsb":
            best_acc = best_metric * 100
        else:
            best_acc = best_metric * 100

        # Include both final and best metrics in results
        eval_results = {**final_eval_results, "best_metric": best_metric}

        # Clean up
        del model, trainer
        free_memory()

        return eval_results, trainable_params, best_acc


def run_experiments(
    base_model,
    tokenizer,
    dataset,
    task,
    configurations,
    num_runs=2,
    debug=False,
    hyperparams=None,
):
    results = []
    for (
        block_share,
        use_orthogonal,
        compound_pattern,
        compound_type,
        num_adapters,
        adapter_multiplicative,
        rank_options,
        vqc_adapter_options,
        vqc_adapter_type_options,
    ) in configurations:
        config_name = f"bs_{block_share}_uo_{use_orthogonal}_cp_{'-'.join(compound_pattern)}_ct_{compound_type}_na_{num_adapters}_am_{adapter_multiplicative}_ro_{rank_options}_vao_{vqc_adapter_options}_vato_{vqc_adapter_type_options}"
        print(f"Running experiments for configuration: {config_name}")

        config_results = []
        for run in range(num_runs):
            print(f" Reloading peft...")
            reload_peft()

            print(f" Free memory...")
            free_memory()
            print(f"  Run {run + 1}/{num_runs}")

            seed = generate_unique_seed()
            print(f"  Using seed: {seed}")
            eval_results, params, best_acc = run_experiment(
                base_model,
                tokenizer,
                dataset,
                task,
                block_share,
                use_orthogonal,
                compound_pattern,
                compound_type,
                num_adapters,
                adapter_multiplicative,
                rank_options,
                vqc_adapter_options,
                vqc_adapter_type_options,
                debug=debug,
                seed=seed,
                hyperparams=hyperparams,
            )
            if eval_results is not None:
                if task == "cola":
                    final_acc = eval_results.get("eval_matthews_correlation", 0.0) * 100
                elif task == "stsb":
                    pearson = eval_results.get("eval_pearson", 0.0)
                    spearman = eval_results.get("eval_spearmanr", 0.0)
                    final_acc = (pearson + spearman) / 2 * 100
                else:
                    final_acc = eval_results.get("eval_accuracy", 0.0) * 100
            else:
                final_acc = 0.0
                best_acc = 0.0

            config_results.append(
                {
                    "run": run + 1,
                    "final_accuracy": final_acc,
                    "best_accuracy": best_acc,
                    "params": params,
                    "seed": seed,
                }
            )

        avg_final_accuracy = np.mean([r["final_accuracy"] for r in config_results])
        std_final_accuracy = np.std([r["final_accuracy"] for r in config_results])
        avg_best_accuracy = np.mean([r["best_accuracy"] for r in config_results])
        std_best_accuracy = np.std([r["best_accuracy"] for r in config_results])

        results.append(
            {
                "block_share": block_share,
                "use_orthogonal": use_orthogonal,
                "compound_pattern": "-".join(compound_pattern),
                "compound_type": compound_type,
                "num_adapters": num_adapters,
                "adapter_multiplicative": adapter_multiplicative,
                "rank_options": rank_options,
                "vqc_adapter_options": vqc_adapter_options,
                "vqc_adapter_type_options": vqc_adapter_type_options,
                "avg_final_accuracy": avg_final_accuracy,
                "std_final_accuracy": std_final_accuracy,
                "avg_best_accuracy": avg_best_accuracy,
                "std_best_accuracy": std_best_accuracy,
                "params": config_results[0]["params"],
                "individual_runs": config_results,
            }
        )

    return pd.DataFrame(results)


def analyze_results(df):
    display_columns = [
        col
        for col in df.columns
        if col not in ["std_final_accuracy", "std_best_accuracy", "params"]
    ]
    display_columns += ["std_final_accuracy", "std_best_accuracy", "params"]

    print("\nOverall Results:")
    print(df[display_columns])


def main(
    tasks,
    configurations,
    debug=False,
    debug_sample_size=16,
    load_from_file=None,
    num_runs=1,
    save=False,
):
    model_name = "microsoft/deberta-v3-base"
    # Define per-task hyperparameters
    task_hyperparams = {
        "mnli": {"num_train_epochs": 8, "learning_rate": 8e-5},
        "sst2": {"num_train_epochs": 4, "learning_rate": 2e-4},
        "mrpc": {"num_train_epochs": 20, "learning_rate": 9e-4},
        "cola": {"num_train_epochs": 10, "learning_rate": 4e-4},
        "qnli": {"num_train_epochs": 10, "learning_rate": 2e-4},
        "qqp": {"num_train_epochs": 14, "learning_rate": 3e-4},
        "rte": {"num_train_epochs": 40, "learning_rate": 3e-4},
        "stsb": {"num_train_epochs": 8, "learning_rate": 5e-3},
    }
    for task in tasks:
        print(f"Processing task: {task}")
        if load_from_file:
            results_df = load_results(load_from_file)
            print(f"Loaded results from {load_from_file}")
        else:
            # Initialize model, tokenizer, and dataset once per task
            base_seed = generate_unique_seed()
            print(f"Using base seed: {base_seed}")
            base_model = initialize_model(model_name, task, base_seed)
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            dataset = load_glue_dataset(task, debug, debug_sample_size)

            results_df = run_experiments(
                base_model,
                tokenizer,
                dataset,
                task,
                configurations,
                num_runs=num_runs,
                debug=debug,
                hyperparams=task_hyperparams.get(task),
            )
            if save:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                save_results(
                    results_df,
                    filename=f"compound_adapter_results_{task}_{timestamp}.csv",
                )

        analyze_results(results_df)

import itertools

# Define the basic parameters
rank_options = [3, 5, 11]
block_share_options = [False]
use_orthogonal_options = [True]
num_adapters_values = [1, 4]
adapter_multiplicative_options = [True]
compound_components = ['comp_1', 'comp_2', 'comp_3']
compound_types = [ 'comp']
max_components = 3


vqc_adapter_options = [False, True]
vqc_adapter_type_options = ['RBS', 'BS']

# Generate all possible compound patterns
compound_patterns = [list(combo) for i in range(1, max_components + 1)
                     for combo in itertools.combinations(compound_components, i)]

# Generate all configurations
all_configurations = list(itertools.product(block_share_options,use_orthogonal_options, compound_patterns, compound_types,num_adapters_values, adapter_multiplicative_options, rank_options, vqc_adapter_options, vqc_adapter_type_options))

# Example: Filter configurations (e.g., exclude single component patterns)
filtered_configurations = [config for config in all_configurations if len(config[2]) > 1]

# Example: Generate specific configurations
specific_configurations = [
    config for config in all_configurations
    if ( 'comp_1' in config[2] )  and (len(config[2]) > 1)
]

# Print some examples
print("All configurations:", len(all_configurations))
print("Filtered configurations:", len(filtered_configurations))
print("Specific configurations:", len(specific_configurations))

print("\nExample specific configurations:")
for config in specific_configurations:
    print(config)

# Use in main script
configurations_for_experiment = specific_configurations  # or specific_configurations

# configurations_for_experiment = [(False, True, ['comp_1', 'comp_2'], 'comp', 5, True, 3, True, 'BS'),
#                                  (False, True, ['comp_1', 'comp_2'], 'comp', 5, True, 3, True, 'RBS'),
#                                  (False, True, ['comp_1', 'comp_2', 'comp_3'], 'comp', 5, True, 3, True, 'BS'),
#                                  (False, True, ['comp_1', 'comp_2', 'comp_3'], 'comp', 5, True, 3, True, 'RBS'),]

configurations_for_experiment = [(False, True, ['comp_1', 'comp_2'], 'comp', 1, True, 3, True, 'RBS'),]

# all_configurations = [(False, ['comp_1', 'comp_2'], 'comp')]
# all_configurations.append((False, ['comp_1'], 'comp'))
# configurations_for_experiment = all_configurations

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEBUG_SAMPLE_SIZE =16  # debug mode downsampling
# tasks = ["mnli", "qnli", "sst2", "cola", "qqp", "rte", "mrpc", "stsb"]
tasks = ["stsb"]
# To run new experiments and save results:
# main(tasks=tasks, configurations =configurations_for_experiment,debug=False , debug_sample_size=DEBUG_SAMPLE_SIZE, save=True)

# To load previous results and analyze:
# main(task=task, configurations =configurations_for_experiment, load_from_file="compound_adapter_results_20241002_083952.csv")

# main(task=task, configurations =configurations_for_experiment, load_from_file="compound_adapter_results_20240928_024129.csv")

import logging, torch, pandas as pd
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("compound-hpo")
print("CUDA available:", torch.cuda.is_available())

# %% 3️⃣  –  Per-task search-space definition
#
# 1.  Base settings (your current best) -------------------------------
task_hyperparams = {
    "mnli": {"num_train_epochs":  8, "learning_rate": 8e-5},
    # "sst2": {"num_train_epochs":  4, "learning_rate": 2e-4},
    # "mrpc": {"num_train_epochs": 20, "learning_rate": 9e-4},
    # "cola": {"num_train_epochs": 10, "learning_rate": 4e-4},
    # "qnli": {"num_train_epochs": 10, "learning_rate": 2e-4},
    # "qqp" : {"num_train_epochs": 14, "learning_rate": 3e-4},
    # "rte" : {"num_train_epochs": 40, "learning_rate": 3e-4},
    # "stsb": {"num_train_epochs": 15, "learning_rate": 7e-3},
}

# 2.  Relative search windows ----------------------------------------
lr_multipliers     = [0.5, 0.8, 1.0, 1.25, 1.5]    # × base-LR
epoch_multipliers  = [0.75, 1.0, 1.25]             # × base-epochs
seeds              = [1234]              # three reproducible seeds

# 3.  Compound-adapter knobs (fixed best choices) --------------------
block_share             = True
use_orthogonal          = True
compound_pattern        = ["comp_1", "comp_2"]
compound_type           = "comp"
num_adapters            = 4
adapter_multiplicative  = True
rank_options            = 3
vqc_adapter_options     = False
vqc_adapter_type_options= None
vqc_adapter_layers_opts = None

tasks        = list(task_hyperparams.keys())   # run all; slice if desired
model_name   = "microsoft/deberta-v3-base"
debug        = False                           # flip True for a smoke test


# %% 4️⃣  –  Core per-task sweep loop
all_results = []

for task in tasks:
    base_cfg = task_hyperparams[task]
    base_lr, base_epochs = base_cfg["learning_rate"], base_cfg["num_train_epochs"]
    
    lr_grid    = [round(base_lr * f, 10) for f in lr_multipliers]
    epoch_grid = sorted({max(1, int(round(base_epochs * f))) for f in epoch_multipliers})
    
    logger.info(f"\n### Task: {task} | LR grid={lr_grid} | Epoch grid={epoch_grid}")
    
    # Shared objects for this GLUE task
    seed0       = generate_unique_seed()
    base_model  = initialize_model(model_name, task, seed0)
    tokenizer   = AutoTokenizer.from_pretrained(model_name)
    dataset     = load_glue_dataset(task, debug=debug)
    
    for lr in lr_grid:
        for n_epochs in epoch_grid:
            hparams = {"learning_rate": lr, "num_train_epochs": n_epochs}
            
            for seed in seeds:
                logger.info(f"▶️  {task} | lr={lr:.1e} | epochs={n_epochs} | seed={seed}")
                eval_res, n_params, best_acc = run_experiment(
                    base_model, tokenizer, dataset, task,
                    block_share, use_orthogonal,
                    compound_pattern, compound_type,
                    num_adapters, adapter_multiplicative,
                    rank_options,
                    vqc_adapter_options, vqc_adapter_type_options,
                    debug=debug, seed=seed, hyperparams=hparams,
                )
                
                # -------- record result --------
                if task == "cola":
                    final_acc = eval_res.get("eval_matthews_correlation", 0.0) * 100
                elif task == "stsb":
                    pears   = eval_res.get("eval_pearson",   0.0)
                    spear   = eval_res.get("eval_spearmanr", 0.0)
                    final_acc = (pears + spear) / 2 * 100
                else:
                    final_acc = eval_res.get("eval_accuracy", 0.0) * 100
                
                all_results.append(
                    dict(task=task, lr=lr, epochs=n_epochs, seed=seed,
                         final_accuracy=final_acc, best_accuracy=best_acc,
                         params=n_params)
                )

print(f' Final results:')
print(all_results)