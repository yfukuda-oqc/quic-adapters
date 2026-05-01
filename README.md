# QuIC Adapters

Code release for **QuIC: Quantum-Inspired Compound Adapters for Parameter-Efficient Fine-Tuning**.

QuIC extends the orthogonal fine-tuning family (OFT, BOFT) using exterior algebra. Each adapter block is built from the $k$-th compound matrices $\mathcal{C}_k(Q)$ of a single learned rotation $Q \in \mathrm{SO}(n)$. By the Cauchy–Binet theorem, $\mathcal{C}_k(Q)$ is itself orthogonal and is determined by $Q$, so the construction generates orthogonal blocks of effective dimension $\sum_{k=1}^K \binom{n}{k}$ from only the $\binom{n}{2}$ parameters of the base matrix. The compound order $K$ trades parameter count against expressiveness without changing what is trained.

The repo is a fork of [HuggingFace PEFT](https://github.com/huggingface/peft) that adds `PeftType.COMPOUND` plus the training and evaluation scripts used in the paper.

## What's in here

```
quic-adapters/
├── peft/                       # PEFT fork with the compound adapter
│   └── src/peft/tuners/compound/
│       ├── config.py           # CompoundConfig dataclass
│       ├── layer.py            # Cayley transform, compound construction, block-diagonal forward
│       ├── model.py            # CompoundModel — maps nn.Linear → compound layer
│       ├── DLA.py              # Dynamical Lie algebra utilities
│       ├── RBS_Circuit.py      # Reconfigurable Beam Splitter VQC (optional)
│       └── Linear_Optics.py    # Photonic / Fock-basis VQC (optional)
├── scripts/
│   ├── glue_optuna_hpo.py      # GLUE HPO across 9 tasks (Optuna)
│   ├── glue_all_tasks.py       # Deterministic GLUE sweep across configs × seeds
│   ├── compound_script.py      # Single-task GLUE fine-tuning
│   ├── compound_vtab1k.py      # VTAB-1k training and evaluation
│   ├── vtab_dmlab_hpo.py       # DMLab-specific HPO sweep
│   ├── build_metamathqa_40k.py # Reproduce the 40K MetaMathQA subset
│   ├── lora_comparison.py      # LoRA r=2 reference run on GLUE
│   ├── experiment_block_size_ablation.py  # Table 3 sweep on MRPC
│   ├── experiment_boft_subsumption.py     # BOFT subsumption check
│   └── validate_scripts.py     # Pre-flight checks for batch scripts
├── batch/                      # SLURM templates (LIP6/A100)
│   ├── batch_hpo.sh            # GLUE HPO submission
│   ├── batch.sh                # Generic single-job template
│   └── batch_math_T112_metamathqa.sh  # MetaMathQA-40K matched-protocol run
├── requirements.txt
├── LICENSE
└── README.md
```

## Setup

```bash
git clone git@github.com:SnehalRaj/quic-adapters.git
cd quic-adapters

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e peft/                 # install the local PEFT fork
```

The local PEFT fork is editable; `peft` is *not* installed from PyPI. Setting `pip install -e peft/` is what makes `from peft import CompoundConfig` resolve to this repo's code.

GPU memory: GLUE / VTAB fit on a single A100 40GB MIG slice in FP16. LLaMA-2-7B runs (Math10K, Commonsense170K, MetaMathQA-40K) need an 80GB card or a 40GB slice with batch size ≤ 4.

## Quick start

```python
from peft import CompoundConfig, get_peft_model
from transformers import AutoModelForSequenceClassification

base = AutoModelForSequenceClassification.from_pretrained(
    "microsoft/deberta-v3-base", num_labels=2
)

cfg = CompoundConfig(
    r=3,                                # number of diagonal blocks per layer
    compound_pattern=["comp_1", "comp_2"],   # 𝒞₁ ⊕ 𝒞₂
    compound_type="comp",               # determinant on minors (default)
    use_orthogonal=True,                # Cayley parametrization — must stay True
    num_adapters=1,
    adapter_multiplicative=True,        # multiplicative composition
    use_offset_blocks=False,            # circular permutations between adapters
    target_modules=["query_proj", "key_proj", "value_proj", "output.dense"],
    task_type="SEQ_CLS",
)

model = get_peft_model(base, cfg)
model.print_trainable_parameters()      # ~36K params on DeBERTa-base
```

The non-negotiable knob is `use_orthogonal=True`. Removing it collapses training (STS-B drops from 68.70 → 27.32), and a sum of orthogonal matrices is not orthogonal — additive composition (`adapter_multiplicative=False`) does not train either. The construction is exact-merge at inference: `model.merge_and_unload()` writes $\Delta W_Q \cdot W^*$ into the base layer and removes the adapter.

## Adapter configurations

The named configurations used in the paper are defined as a registry in `scripts/glue_optuna_hpo.py`. Each is a `CompoundConfig` plus a target-module set.

| Name | Compound | Adapters | Offset | Targets | DeBERTa params |
|---|---|---|---|---|---|
| `baseline` | $\mathcal{C}_1 \oplus \mathcal{C}_2$ | 1 | no | Q, K, V, O | ~36K |
| `H1_more_modules` | $\mathcal{C}_1 \oplus \mathcal{C}_2$ | 1 | no | Q, K, V, O, FFN | ~45K |
| `H7_offset_2x` | $\mathcal{C}_1 \oplus \mathcal{C}_2$ | 2 | **yes** | Q, K, V, O | ~71K |
| `H3_offset_4x` | $\mathcal{C}_1 \oplus \mathcal{C}_2$ | 4 | **yes** | Q, K, V, O | ~141K |
| `c3_baseline` | $\mathcal{C}_1 \oplus \mathcal{C}_2 \oplus \mathcal{C}_3$ | 1 | no | Q, K, V, O | ~25K |
| `c3_H7_offset_2x` | $\mathcal{C}_1 \oplus \mathcal{C}_2 \oplus \mathcal{C}_3$ | 2 | yes | Q, K, V, O | ~50K |
| `c3_H3_offset_4x` | $\mathcal{C}_1 \oplus \mathcal{C}_2 \oplus \mathcal{C}_3$ | 4 | yes | Q, K, V, O | ~89K |

`use_offset_blocks=True` with `num_adapters > 1` applies circular shifts between successive adapters so their product covers cross-subspace rotations. Without offsets, multiplying block-diagonal matrices gives back the same block-diagonal structure — no expressiveness gain.

## Reproducing the paper

The four benchmarks below cover Tables 1, 2, 11, 12 plus the ablations.

### GLUE on DeBERTaV3-base (Table 2)

```bash
# HPO (Optuna) on a single task — submits one SLURM job per task
bash batch/batch_hpo.sh mrpc

# Or all 9 GLUE tasks at once
bash batch/batch_hpo.sh all

# Override the trial budget if needed
N_TRIALS=50 bash batch/batch_hpo.sh rte
```

After HPO finishes, validate the top trials at three seeds to get the reported numbers:

```bash
python3 scripts/glue_optuna_hpo.py --task rte --validate-only --n-validate 3
```

The HPO search ranges (used identically for QuIC and the LoRA r=2 reference run):
- learning rate $[5{\times}10^{-5}, 5{\times}10^{-3}]$, log-uniform
- epochs $[5, 120]$, task-dependent
- batch size $\{16, 32, 64, 128\}$
- weight decay $[0, 0.1]$
- warmup ratio $[0, 0.2]$
- scheduler $\{\texttt{cosine}, \texttt{cosine\_with\_restarts}\}$
- rank $r \in \{2, 3, 4\}$
- target modules: attention-only vs. attention + FFN

Read the best trials out of the SQLite study:

```python
import optuna
study = optuna.load_study(
    study_name="compound_hpo_mrpc",
    storage="sqlite:///optuna_studies/compound_hpo_mrpc.db",
)
top = sorted([t for t in study.trials if t.value], key=lambda t: t.value, reverse=True)[:5]
for t in top:
    print(f"{t.value:.2f}% | {t.params}")
```

For the LoRA r=2 baseline that appears in Table 2:

```bash
python3 scripts/lora_comparison.py --task mrpc --rank 2 --seed 42
```

### VTAB-1k on DINOv2-large (Table 1)

```bash
# All 5 VTAB-1k tasks with the published per-task hyperparameters
python3 scripts/compound_vtab1k.py --tasks cifar100 pets svhn resisc45 dmlab \
    --adapter baseline --seed 42

# DMLab benefits from a dedicated HPO sweep (the 57.25% headline)
python3 scripts/vtab_dmlab_hpo.py --n-trials 30
```

Reference numbers we obtained on a 40GB A100 MIG slice in FP16:

| Task | Config | Params | seed=42 |
|---|---|---|---|
| CIFAR-100 | baseline | 237K | 85.75 |
| Pets | c3_baseline | 69K | 95.67 |
| SVHN | H7_offset_2x | 280K | 91.74 |
| RESISC45 | H7_offset_2x | 316K | 88.27 |
| DMLab | baseline (HPO-tuned) | 141K | 57.25 |

A 3-seed reproduction of the four headline tasks (seeds {42, 7, 13}) is reported in the paper appendix.

### Math10K and MetaMathQA-40K on LLaMA-2-7B (Table 11)

These runs use the [LLM-Adapters](https://github.com/AGI-Edgerunners/LLM-Adapters) finetune.py loop with our `peft/` fork. Two patches are needed in upstream LLM-Adapters: a `--seed` CLI flag in `finetune.py` and a `.copy()` of `target_modules` in `run.py:178` (or your equivalent path) to prevent dict mutation across processes.

Math10K, $r{=}2$, three target modules, three seeds:

```bash
# Train (LLM-Adapters finetune.py invoked from your local checkout)
for s in 42 7 13; do
  python3 -m llm_adapters.finetune \
      --base_model meta-llama/Llama-2-7b-hf \
      --data_path ft-training_set/math_10k.json \
      --output_dir trained_models/math10k_r2_seed${s} \
      --adapter_name compound \
      --rank 2 \
      --target_modules q_proj v_proj up_proj \
      --num_epochs 5 --batch_size 16 --micro_batch_size 4 \
      --learning_rate 1e-4 --cutoff_len 256 --seed ${s}
done
```

MetaMathQA-40K under BOFT's exact protocol (matched-data, matched-backbone reference comparison):

```bash
python3 scripts/build_metamathqa_40k.py --seed 42 \
    --output ft-training_set/math_metamathqa_40k.json

bash batch/batch_math_T112_metamathqa.sh
# Internally: lr=8e-4, bs=64, 2 epochs, cutoff=512, cosine, warmup=100,
#             max_new_tokens=512 at eval (avoids cutting off "The answer is …")
```

Reported numbers (from the paper):

| Run | Seeds | GSM8K |
|---|---|---|
| Math10K, $r{=}2$, $q,v,up$ | 42, 7, 13 | $47.56 \pm 1.07$ |
| MetaMathQA-40K, $r{=}2$, $q,v,up$ | 42, 7 | $48.37 \pm 2.69$ |
| BOFT (paper, 7 modules) | — | 50.6 |

The seven-target-module MetaMathQA run is the natural next experiment; the script above accepts `--target_modules q_proj k_proj v_proj o_proj up_proj gate_proj down_proj` to reproduce it.

### Commonsense170K on LLaMA-2-7B (Table 12)

```bash
python3 -m llm_adapters.finetune \
    --base_model meta-llama/Llama-2-7b-hf \
    --data_path ft-training_set/commonsense_170k.json \
    --output_dir trained_models/cs170k_H7 \
    --adapter_name compound --adapter_config H7_offset_2x \
    --rank 3 --num_epochs 3 \
    --learning_rate 3e-4 --cutoff_len 256 --seed 42
```

The H7 configuration on attention-only projections gets HellaSwag $90.77\%$ at $\sim$2M params (compared to LoRA r=32 at $83.6\%$ on $\sim$60M params).

## Practical notes

- **Why orthogonality is non-negotiable.** Removing the Cayley constraint on STS-B drops accuracy from 68.7 to 27.3. Lemma 1 in the paper proves that $\mathcal{C}_k(Q)$ stays orthogonal at every order, and the empirical collapse without it is severe.
- **Why $\mathcal{C}_1$ is required.** Removing the first-order term and training only $\mathcal{C}_2$ or $\mathcal{C}_3$ collapses to chance (40–42% on STS-B). Every gradient path to the base $Q$ then passes through a determinant; we suspect this damps gradients near zero-init, but we do not have direct empirical evidence yet — see the ablation in Section 5 of the paper.
- **Block-size trade-off.** QuIC dominates at large blocks ($b{=}256$: 88.97% on MRPC at 53K params vs OFT's 85.54% at 7.1M). OFT dominates at small blocks ($b{=}8$: 89.71% at 249K vs QuIC's 84.07% at 31K). The crossover sits around $r \in [16, 48]$.
- **Compound orders $K \geq 4$.** The block-size budget admits them — at $b{=}256$, $K{=}4$ with $n{=}9$ packs 255 of 256 dimensions from only 36 parameters per block. We did not include $K \geq 4$ in the main experiments because $\mathcal{C}_1 \oplus \mathcal{C}_2$ already produced the headline accuracy results within available compute and we observed (in pilot runs) that higher-order determinants are more sensitive to learning-rate schedules.
- **4-bit quantization.** The current implementation is not compatible with `bnb.nn.Linear4bit`: wrapping creates trainable base weights inadvertently. This is a wrapping-order issue in PEFT, not a structural constraint of the compound construction. Use FP16 for now.
- **Inference cost is zero.** Like all multiplicative orthogonal adapters, QuIC merges into the base weights at serving time: $W_{\text{merged}} = \Delta W_Q \cdot W^*$. After `merge_and_unload()`, inference matches the unmodified model.

## Cluster setup

The batch scripts target the LIP6 Convergence cluster (A100 GPUs, SLURM). Adapt these lines for your environment:

- `#SBATCH --gpus-per-node=a100_3g.40gb:1` → your GPU partition / MIG slice
- `source ~/dla-adapters/dla/bin/activate` → your venv path
- `cd ~/dla-adapters` → your repo path

`scripts/validate_scripts.py` runs pre-submission checks (shebang lines, mutually exclusive flag combinations, fp16/bf16 consistency, CLI case for adapter type) and is wired into a pre-`sbatch` hook in our setup.

## Citing this work

```bibtex
@inproceedings{raj2026quic,
  title={QuIC Adapters: Quantum-Inspired Compound Adapters for Parameter-Efficient Fine-Tuning},
  author={Raj, Snehal and Coyle, Brian},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```

## License

Apache-2.0, inheriting the upstream PEFT license. The LLaMA-2-7B base model used in our LLM experiments is governed by Meta's research license; the GLUE, VTAB-1k, Math10K, MetaMathQA, and Commonsense170K datasets retain their respective licenses, which we accessed through the standard HuggingFace dataset loaders.
