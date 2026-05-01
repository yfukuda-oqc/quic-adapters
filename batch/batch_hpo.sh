#!/bin/bash
# Submit Optuna HPO jobs to SLURM for one or more GLUE tasks.
#
# Usage:
#   bash batch_hpo.sh stsb rte          # submit 2 jobs
#   bash batch_hpo.sh all               # submit all 9 GLUE tasks
#   N_TRIALS=50 bash batch_hpo.sh rte   # override trial count
#
# Each task gets its own independent SLURM job.
# Results are stored in optuna_studies/ (SQLite, resumable).
# Re-running the same command resumes from where it left off.
#
# After HPO, validate the best configs:
#   python3 glue_optuna_hpo.py --task rte --validate-only --n-validate 3

set -e

N_TRIALS="${N_TRIALS:-80}"
ALL_TASKS=(mrpc cola stsb rte sst2 qqp mnli qnli wnli)

# ---- Parse task arguments ----
if [ $# -eq 0 ]; then
    echo "Usage: bash batch_hpo.sh <task1> [task2 ...] | all"
    echo "Tasks: ${ALL_TASKS[*]}"
    exit 1
fi

if [ "$1" = "all" ]; then
    TASKS=("${ALL_TASKS[@]}")
else
    TASKS=("$@")
fi

# ---- Validate tasks ----
for task in "${TASKS[@]}"; do
    valid=false
    for t in "${ALL_TASKS[@]}"; do
        [ "$task" = "$t" ] && valid=true && break
    done
    if [ "$valid" = false ]; then
        echo "Error: unknown task '$task'. Valid tasks: ${ALL_TASKS[*]}"
        exit 1
    fi
done

# ---- Submit one job per task ----
echo "Submitting ${#TASKS[@]} HPO job(s) with $N_TRIALS trials each..."
echo ""

JOBS=()
for task in "${TASKS[@]}"; do
    JOB_ID=$(sbatch --parsable <<SBATCH_EOF
#!/bin/bash
#SBATCH --job-name=hpo_${task}
#SBATCH --output=hpo_${task}-%j.out
#SBATCH --error=hpo_${task}-%j.err
#SBATCH --nodes=1
#SBATCH --gpus-per-node=a100_3g.40gb:1
#SBATCH --time=1440
#SBATCH --mem=32G

source ~/dla-adapters/dla/bin/activate
cd ~/dla-adapters

# Log GPU utilization every 60s
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total --format=csv -l 60 > gpu_monitor_\${SLURM_JOB_ID}.csv &
NVIDIA_PID=\$!

python3 glue_optuna_hpo.py \\
    --task ${task} \\
    --n-trials ${N_TRIALS} \\
    --skip-validation \\
    --study-name compound_hpo_${task}_v3

kill \$NVIDIA_PID 2>/dev/null
SBATCH_EOF
    )
    echo "  ${task}: job ${JOB_ID}"
    JOBS+=("${task}:${JOB_ID}")
done

echo ""
echo "Monitor with:"
echo "  squeue -u \$USER"
for entry in "${JOBS[@]}"; do
    task="${entry%%:*}"
    job="${entry##*:}"
    echo "  tail -f hpo_${task}-${job}.err"
done
echo ""
echo "After completion, validate best configs:"
echo "  python3 glue_optuna_hpo.py --task <TASK> --validate-only --n-validate 3"
