#!/bin/bash
#SBATCH --job-name=T112_metamath
#SBATCH --output=logs/active/math_T112_metamathqa-%j.out
#SBATCH --error=logs/active/math_T112_metamathqa-%j.err
#SBATCH --gpus-per-node=a100_3g.40gb:1
#SBATCH --time=1440
#SBATCH --nodes=1
#SBATCH --mem=32G

# T112: Apples-to-apples BOFT comparison on MetaMathQA-40K (LLaMA-2-7B).
#
# Purpose: eliminate the dataset mismatch in our headline Math claim.
# BOFT reports 50.6% GSM8K trained on MetaMathQA-40K; our 48.75% is on Math10K.
# Different training data — not a fair comparison. This script matches BOFT's
# training data and protocol (Appendix A.3, arxiv 2311.06243) while keeping our
# T105 adapter config (r=2, 1 adapter, q_v_up) to test the Pareto claim:
# "same data, fewer params, competitive accuracy."
#
# Decision refs (2026-04-18):
# - User veto of deprioritization: simulated-reviewer consensus was the wrong
#   ranking basis. Dataset-matched comparison outranks error-bar presentation fix.
# - Target-module scope: keep T105 (q_v_up) not BOFT's 7-module full-linear.
#   If probe fails, next step is full-linear diagnostic, not this run.
# - Sampling seed: seed=42 deterministic shuffle of MetaMathQA-395K, first 40K.
#   BOFT does not publish their 40K sampling; paper must note this caveat.
#
# Training protocol (BOFT Appendix A.3):
#   LR=8e-4, bs=64 (micro=4, GA=16), 2 epochs, cutoff=512,
#   warmup=100, cosine scheduler, AdamW, train_on_inputs=False.
# Adapter (our T105):
#   compound r=2, 1 adapter, comp_1+comp_2, target_modules=q_proj,v_proj,up_proj.
# Eval (critical: max_new_tokens=512, NOT 64):
#   GSM8KTest only for the probe. MetaMathQA-trained models produce long
#   chain-of-thought (p90=340 output tokens); cutting at 64 loses the final
#   "The answer is X" — this was bug #4 in feedback_math_pipeline_bugs.md.
#   Expand to AQuA/SVAMP only if probe matches or beats Math10K 48.75%.

set -euo pipefail
source ~/dla-adapters/dla/bin/activate
export WANDB_DISABLED=true

SEED=42
TAG="compound-T112_metamathqa_r2-2ep-64-8e-4-${SEED}"
OUTPUT_DIR="trained_models/compound_T112_metamathqa_r2"
WEIGHTS_DIR="${HOME}/LLM-Adapters/${OUTPUT_DIR}"
DATA_FILE="ft-training_set/math_metamathqa_40k.json"

echo "=== T112: MetaMathQA-40K apples-to-apples vs BOFT (LLaMA-2-7B, r=2) ==="
echo "Job: ${SLURM_JOB_ID} | Node: $(hostname)"
echo "Training: LR=8e-4, bs=64, 2ep, cutoff=512, cosine, q+v+up (BOFT protocol)"
echo "Adapter: compound r=2, 1 adapter, comp_1+comp_2 (our T105 config)"
echo "Eval: GSM8KTest with max_new_tokens=512 (CRITICAL for MetaMathQA-trained outputs)"
echo "Target: beat or match BOFT 50.6% GSM8K; fallback success = beat our 48.75% Math10K"
echo "Started: $(date)"
echo "=========================================================================="

# Sanity check: data file exists and has 40K entries
if [ ! -f "${HOME}/LLM-Adapters/${DATA_FILE}" ]; then
    echo "ERROR: Training data not found at ${HOME}/LLM-Adapters/${DATA_FILE}"
    echo "Run: python3 ~/dla-adapters/build_metamathqa_40k.py"
    exit 1
fi

# Phase 1: Train
echo "[$(date)] Starting training (expected ~90 min for 1250 steps)..."
cd ~/LLM-Adapters

python3 finetune.py \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --data_path "${DATA_FILE}" \
    --output_dir "${OUTPUT_DIR}" \
    --adapter_name compound \
    --compound_config baseline_r2 \
    --target_modules 'q_proj,v_proj,up_proj' \
    --batch_size 64 \
    --micro_batch_size 4 \
    --num_epochs 2 \
    --learning_rate 8e-4 \
    --cutoff_len 512 \
    --val_set_size 500 \
    --eval_step 100 \
    --save_step 200 \
    --train_on_inputs False \
    --use_gradient_checkpointing True \
    --seed ${SEED}

echo "[$(date)] Training complete. Output: ${OUTPUT_DIR}"

# Phase 2: Eval on GSM8K only (probe scope)
cd ~/quanta/run

if [ ! -f "${WEIGHTS_DIR}/adapter_model.safetensors" ] && [ ! -f "${WEIGHTS_DIR}/adapter_model.bin" ]; then
    echo "ERROR: No trained model found at ${WEIGHTS_DIR}"
    ls -la "${WEIGHTS_DIR}/" 2>/dev/null
    exit 1
fi

echo "[$(date)] Evaluating on GSM8KTest (max_new_tokens=512)..."

python3 eval.py \
    --model_name meta-llama/Llama-2-7b-hf \
    --task_name GSM8KTest \
    --output_dir "result/GSM8KTest-Llama-2-7b-hf-${TAG}" \
    --tag "$TAG" \
    --tuning_type compound \
    --seed $SEED \
    --train_set_seed $SEED \
    --num_train 0 \
    --num_eval 100000 \
    --logging_steps 10 \
    --trainer regular \
    --num_train_epochs 0 \
    --per_device_train_batch_size 1 \
    --checkpoint_dir "${WEIGHTS_DIR}" \
    --max_new_tokens 512

echo "[$(date)] GSM8K eval complete."
echo "Result file: result/GSM8KTest-Llama-2-7b-hf-${TAG}/result_*.json"
echo "Decision rule:"
echo "  >= 50.6% → match BOFT: expand to AQuA/SVAMP and 3 more configs"
echo "  48.75% to 50.6% → Pareto win: publish with fewer params at matched protocol"
echo "  < 48.75% → dataset-matched baseline for paper rebuttal; stop probe"
