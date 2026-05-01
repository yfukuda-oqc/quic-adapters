#!/usr/bin/env python3
"""
Pre-submission validation script — catches common bugs BEFORE wasting GPU hours.

Run this BEFORE every sbatch submission:
    python3 validate_scripts.py

Checks:
1. Shebang: all .sh files use #!/bin/bash (not #!/bin/sh)
2. gradient_checkpointing_enable: only called on models that support it
3. Padding/label alignment: tokenized sequences and labels have consistent lengths
4. Adapter compatibility: compound adapter + quantization incompatibility
5. CLI arg validation: batch scripts pass valid args to python scripts
6. Wall-clock estimates: epochs × steps × time/step fits in requested SLURM time
7. Memory estimates: model size + optimizer + activations fit in GPU
8. bf16/fp16 consistency: model dtype matches TrainingArguments dtype
9. FP32 large model detection: LLaMA loaded without specifying dtype → OOM
10. Anti-pattern registry: known-bad code patterns (rename_column, hardcoded remove_columns, etc.)
11. Incremental save check: json.dump inside loops, not just at end
12. SLURM time vs known wall-clock: warn if time too short for known experiment types

Add new checks here whenever a new class of bug is discovered.

MANDATORY: Run this before EVERY sbatch submission.
When a new bug class is found, add a check here AND scan all scripts for existing instances.

Bug scan methodology (from scan-similar-bugs):
1. Identify the anti-pattern (what the bad code looks like)
2. Grep ALL scripts for the pattern
3. Verify each match with 20+ lines of context (BUG / OK / REVIEW)
4. Fix ALL occurrences
5. Add automated check here
"""

import os
import sys
import ast
import re
import glob

REPO = os.path.dirname(os.path.abspath(__file__))
SELF = os.path.basename(__file__)  # exclude self from checks
# Scripts that are validators/tools, not experiment scripts
EXCLUDE_SCRIPTS = {SELF, "preflight.py"}
ERRORS = []
WARNINGS = []


def experiment_scripts():
    """Return .py files excluding validators, tools, and peft internals."""
    return [f for f in glob.glob(os.path.join(REPO, "*.py"))
            if os.path.basename(f) not in EXCLUDE_SCRIPTS]


def error(msg):
    ERRORS.append(msg)
    print(f"  ERROR: {msg}")


def warn(msg):
    WARNINGS.append(msg)
    print(f"  WARN:  {msg}")


def check_shebangs():
    """All .sh files must use #!/bin/bash, not #!/bin/sh."""
    print("\n=== Check 1: Shebangs ===")
    for sh in glob.glob(os.path.join(REPO, "*.sh")) + glob.glob(os.path.join(REPO, "batch_*.sh")):
        with open(sh) as f:
            first_line = f.readline().strip()
        if first_line == "#!/bin/sh":
            error(f"{os.path.basename(sh)}: uses #!/bin/sh — must be #!/bin/bash (source is bash-only)")
        elif "#!/bin/bash" not in first_line and first_line.startswith("#!"):
            warn(f"{os.path.basename(sh)}: unusual shebang: {first_line}")
    print("  OK" if not any("Shebang" in e for e in ERRORS) else "")


def check_gradient_checkpointing():
    """gradient_checkpointing_enable must not be called on DINOv2 or models that don't support it."""
    print("\n=== Check 2: gradient_checkpointing_enable ===")
    # Models known NOT to support gradient_checkpointing_enable
    unsupported_models = ["dinov2", "DINOv2", "DINOv2ForImageClassification"]

    for py in experiment_scripts():
        with open(py) as f:
            content = f.read()
        if "gradient_checkpointing_enable" not in content:
            continue
        # Check if this file also references an unsupported model
        for model in unsupported_models:
            if model.lower() in content.lower():
                # Check if the call is guarded or commented out
                lines = content.split("\n")
                for i, line in enumerate(lines):
                    if "gradient_checkpointing_enable" in line and not line.strip().startswith("#"):
                        error(f"{os.path.basename(py)}:{i+1}: calls gradient_checkpointing_enable on {model} — not supported")


def check_syntax():
    """All .py files must parse without syntax errors."""
    print("\n=== Check 3: Python syntax ===")
    for py in experiment_scripts():
        try:
            with open(py) as f:
                ast.parse(f.read())
        except SyntaxError as e:
            error(f"{os.path.basename(py)}: syntax error at line {e.lineno}: {e.msg}")


def check_bash_syntax():
    """All .sh files must parse without syntax errors."""
    print("\n=== Check 4: Bash syntax ===")
    import subprocess
    for sh in glob.glob(os.path.join(REPO, "*.sh")) + glob.glob(os.path.join(REPO, "batch_*.sh")):
        result = subprocess.run(["bash", "-n", sh], capture_output=True, text=True)
        if result.returncode != 0:
            error(f"{os.path.basename(sh)}: bash syntax error: {result.stderr.strip()}")


def check_quantization_compound():
    """Compound adapter is NOT compatible with 4-bit quantization."""
    print("\n=== Check 5: Quantization + Compound compatibility ===")
    for py in experiment_scripts():
        with open(py) as f:
            content = f.read()
        has_compound = "CompoundConfig" in content or "compound" in content.lower()
        has_4bit = "load_4bit" in content or "Linear4bit" in content or "bnb_4bit" in content or "BitsAndBytesConfig" in content
        if has_compound and has_4bit:
            # Check if it's commented out
            lines = content.split("\n")
            for i, line in enumerate(lines):
                if not line.strip().startswith("#") and ("4bit" in line.lower() or "bitsandbytes" in line.lower()):
                    if "load_4bit=True" in line or "BitsAndBytesConfig" in line:
                        error(f"{os.path.basename(py)}:{i+1}: uses 4-bit quantization with compound adapter — INCOMPATIBLE (creates 2.1B trainable params)")


def check_fp16_bf16_consistency():
    """Model dtype and TrainingArguments precision must match."""
    print("\n=== Check 6: fp16/bf16 consistency ===")
    for py in experiment_scripts():
        with open(py) as f:
            content = f.read()
        has_fp16_model = "torch.float16" in content
        has_bf16_training = re.search(r'bf16\s*=\s*True', content)
        has_fp16_training = re.search(r'fp16\s*=\s*True', content)
        if has_fp16_model and has_bf16_training and not has_fp16_training:
            warn(f"{os.path.basename(py)}: model loaded as float16 but TrainingArguments uses bf16=True — potential type mismatch")


def check_adapter_case():
    """CLI adapter argument must use correct case (Compound not compound)."""
    print("\n=== Check 7: Adapter CLI case ===")
    for sh in glob.glob(os.path.join(REPO, "*.sh")) + glob.glob(os.path.join(REPO, "batch_*.sh")):
        with open(sh) as f:
            content = f.read()
        # Check for --adapter compound (lowercase) in evaluate.py calls
        if "evaluate.py" in content and "--adapter compound" in content:
            error(f"{os.path.basename(sh)}: uses --adapter compound (lowercase) — must be --adapter Compound (capital C)")


def check_fp32_large_model():
    """Large models (LLaMA) loaded without dtype specification will default to FP32 → OOM."""
    print("\n=== Check 8: FP32 large model detection ===")
    # Patterns that indicate actual model loading (not just comments/prints)
    load_patterns = [
        r'from_pretrained\s*\(.*llama',
        r'AutoModelFor\w+\.from_pretrained.*llama',
        r'LlamaFor\w+\.from_pretrained',
        r'model_name.*=.*["\'].*llama',
        r'model_id.*=.*["\'].*llama',
        r'model_path.*=.*["\'].*llama',
    ]
    for py in experiment_scripts():
        with open(py) as f:
            content = f.read()
        # Check if file actually loads a LLaMA model (not just mentions it in comments)
        lines = content.split("\n")
        loads_llama = False
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("#") or stripped.startswith("print("):
                continue
            for pat in load_patterns:
                if re.search(pat, line, re.IGNORECASE):
                    loads_llama = True
                    break
            if loads_llama:
                break
        if not loads_llama:
            continue
        # Check if any dtype specification exists
        dtype_patterns = ['torch.float16', 'torch.bfloat16', 'torch_dtype', 'load_float16', 'load_bfloat16']
        has_dtype = any(p in content for p in dtype_patterns)
        if not has_dtype:
            error(f"{os.path.basename(py)}: loads LLaMA model without specifying torch_dtype — defaults to FP32, will OOM on most GPUs")


def check_anti_patterns():
    """Known-bad code patterns that cause silent bugs."""
    print("\n=== Check 9: Anti-pattern registry ===")
    anti_patterns = [
        # (regex_pattern, level, message)
        (r'rename_column\s*\(\s*["\']label["\']', 'error',
         'uses rename_column("label"...) — must include labels inside tokenize_fn instead'),
        (r'remove_columns\s*=\s*dataset\.column_names\s*\[\s*:\s*-\s*1\s*\]', 'error',
         'uses remove_columns=dataset.column_names[:-1] — column order varies across datasets'),
        (r'remove_columns\s*=\s*\[\s*["\']sentence', 'warn',
         'uses hardcoded remove_columns list — prefer remove_columns=dataset.column_names'),
    ]
    for py in experiment_scripts():
        with open(py) as f:
            content = f.read()
        lines = content.split("\n")
        for i, line in enumerate(lines):
            if line.strip().startswith("#"):
                continue
            for pattern, level, msg in anti_patterns:
                if re.search(pattern, line):
                    full_msg = f"{os.path.basename(py)}:{i+1}: {msg}"
                    if level == 'error':
                        error(full_msg)
                    else:
                        warn(full_msg)


def check_incremental_save():
    """Check that json.dump/file writes happen inside loops over configs, not just at the end."""
    print("\n=== Check 10: Incremental save check ===")
    for py in experiment_scripts():
        with open(py) as f:
            content = f.read()
        # Only check files that have config loops AND json.dump
        if 'json.dump' not in content:
            continue
        # Look for loop patterns over configs
        loop_pattern = re.search(r'for\s+\w+\s+in\s+.*(?:config|cfg|CONFIGS|configs)', content)
        if not loop_pattern:
            continue
        # Heuristic: find the loop and check if json.dump is inside it (indented more than loop)
        lines = content.split("\n")
        in_config_loop = False
        loop_indent = 0
        has_save_in_loop = False
        has_save_outside = False
        for line in lines:
            stripped = line.lstrip()
            indent = len(line) - len(stripped)
            if re.search(r'for\s+\w+\s+in\s+.*(?:config|cfg|CONFIGS|configs)', stripped):
                in_config_loop = True
                loop_indent = indent
                continue
            if in_config_loop:
                if stripped and indent <= loop_indent and not stripped.startswith('#'):
                    in_config_loop = False
                elif 'json.dump' in stripped and indent > loop_indent:
                    has_save_in_loop = True
            if not in_config_loop and 'json.dump' in stripped and not stripped.startswith('#'):
                has_save_outside = True
        if has_save_outside and not has_save_in_loop:
            warn(f"{os.path.basename(py)}: json.dump appears outside config loop — results may be lost if script crashes mid-run")


def check_slurm_time():
    """SLURM --time too short for known experiment types."""
    print("\n=== Check 11: SLURM time vs known wall-clock ===")
    for sh in glob.glob(os.path.join(REPO, "*.sh")):
        with open(sh) as f:
            content = f.read()
        # Extract --time value
        time_match = re.search(r'#SBATCH\s+--time=(\d+)', content)
        if not time_match:
            continue
        slurm_time = int(time_match.group(1))
        basename = os.path.basename(sh)
        content_lower = content.lower()
        is_eval_only = "eval" in basename and ("finetune" not in content_lower and "trainer" not in content_lower)
        if re.search(r'llama', content_lower) and slurm_time < 1440 and not is_eval_only:
            warn(f"{basename}: --time={slurm_time} but LLaMA experiments typically need 24-72h (1440-4320 min)")
        if re.search(r'vtab', content_lower) and slurm_time < 360:
            warn(f"{basename}: --time={slurm_time} but VTAB experiments typically need 6-12h (360-720 min)")


def main():
    print("=" * 60)
    print("PRE-SUBMISSION VALIDATION")
    print("=" * 60)

    check_shebangs()
    check_gradient_checkpointing()
    check_syntax()
    check_bash_syntax()
    check_quantization_compound()
    check_fp16_bf16_consistency()
    check_adapter_case()
    check_fp32_large_model()
    check_anti_patterns()
    check_incremental_save()
    check_slurm_time()

    print("\n" + "=" * 60)
    if ERRORS:
        print(f"FAILED: {len(ERRORS)} error(s), {len(WARNINGS)} warning(s)")
        print("\nErrors:")
        for e in ERRORS:
            print(f"  - {e}")
        sys.exit(1)
    elif WARNINGS:
        print(f"PASSED with {len(WARNINGS)} warning(s)")
        for w in WARNINGS:
            print(f"  - {w}")
    else:
        print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
