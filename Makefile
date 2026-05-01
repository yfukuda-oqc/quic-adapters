# Convenience targets for reproducing the QuIC paper.
#
# Each target invokes a single Python script under scripts/ with the
# hyperparameters used in the paper. Override anything via VAR=value.
#
# Examples:
#     make install
#     make glue TASK=mrpc SEED=42
#     make vtab TASKS="cifar100 pets svhn resisc45 dmlab" SEED=42
#     make metamathqa SEED=42

PYTHON ?= python3
SEED ?= 42

.PHONY: help install glue glue-sweep vtab dmlab metamathqa lora ablate-blocks verify-boft prepare-metamathqa

help:
	@echo "Targets:"
	@echo "  install            Install requirements + the local PEFT fork"
	@echo "  glue TASK=<name>   Run GLUE HPO on one task (mrpc, cola, rte, sst2, stsb, ...)"
	@echo "  glue-sweep         Deterministic GLUE sweep across configs and seeds"
	@echo "  vtab TASKS='...'   Train VTAB-1k on one or more tasks at the published configs"
	@echo "  dmlab              DMLab-specific HPO sweep (recovers the 57.25% headline)"
	@echo "  prepare-metamathqa Build the 40K MetaMathQA subset (seed=42, deterministic)"
	@echo "  metamathqa         Train QuIC on MetaMathQA-40K under BOFT's exact protocol (SLURM)"
	@echo "  lora TASK=<name>   LoRA r=2 reference run on one GLUE task"
	@echo "  ablate-blocks      Reproduce Table 3 (block-size ablation on MRPC)"
	@echo "  verify-boft        Verify BOFT subsumption on MRPC"

install:
	pip install -r requirements.txt
	pip install -e peft/

glue:
	$(PYTHON) scripts/train_glue.py --task $(TASK) --seed $(SEED)

glue-sweep:
	$(PYTHON) scripts/sweep_glue.py --seed $(SEED)

vtab:
	$(PYTHON) scripts/train_vtab.py --tasks $(TASKS) --seed $(SEED)

dmlab:
	$(PYTHON) scripts/tune_dmlab.py --n-trials 30

prepare-metamathqa:
	$(PYTHON) scripts/prepare_metamathqa.py --seed $(SEED) \
	    --output ft-training_set/math_metamathqa_40k.json

metamathqa:
	bash batch/metamathqa.sh

lora:
	$(PYTHON) scripts/train_lora_baseline.py --task $(TASK) --rank 2 --seed $(SEED)

ablate-blocks:
	$(PYTHON) scripts/ablate_block_size.py

verify-boft:
	$(PYTHON) scripts/verify_boft_subsumption.py
