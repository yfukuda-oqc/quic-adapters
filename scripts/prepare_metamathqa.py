#!/usr/bin/env python3
"""T112: build MetaMathQA-40K subset in LLM-Adapters JSON schema.

BOFT (arxiv 2311.06243, Appendix A.3) trains on "MetaMathQA-40K" but does not
publish the 40K sampling scheme. We use a deterministic shuffle of the full
MetaMathQA-395K (seed=42), then take the first 40,000 rows.

Input:  HuggingFace dataset `meta-math/MetaMathQA` (395,000 rows)
Output: <repo>/ft-training_set/math_metamathqa_40k.json
        (list of {"instruction","input","output","answer"} dicts)

Invoke once before T112 training. Re-running with the same seed reproduces
the same subset byte-for-byte.
"""
import argparse
import json
import re
from pathlib import Path

from datasets import load_dataset


ANS_PATTERNS = [
    re.compile(r"The answer is[:\s]+([^\n.]+)", re.IGNORECASE),
    re.compile(r"####\s*([^\n]+)"),
]


def extract_answer(response: str) -> str:
    for pat in ANS_PATTERNS:
        m = pat.search(response)
        if m:
            return m.group(1).strip().rstrip(".")
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=40_000)
    ap.add_argument("--out", type=Path,
                    default=Path.home() / "LLM-Adapters" / "ft-training_set" / "math_metamathqa_40k.json")
    args = ap.parse_args()

    print(f"[T112] Loading meta-math/MetaMathQA (train split)...")
    ds = load_dataset("meta-math/MetaMathQA", split="train")
    print(f"[T112] Full dataset size: {len(ds):,}")

    print(f"[T112] Shuffling with seed={args.seed}, selecting first {args.n:,}...")
    ds = ds.shuffle(seed=args.seed).select(range(args.n))

    type_counts: dict[str, int] = {}
    out_records = []
    for ex in ds:
        out_records.append({
            "instruction": ex["query"].strip(),
            "input": "",
            "output": ex["response"].strip(),
            "answer": extract_answer(ex["response"]),
        })
        t = ex["type"]
        type_counts[t] = type_counts.get(t, 0) + 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        json.dump(out_records, f, indent=2, ensure_ascii=False)

    print(f"[T112] Wrote {len(out_records):,} records to {args.out}")
    print(f"[T112] Size on disk: {args.out.stat().st_size / 1e6:.1f} MB")
    print(f"[T112] Type distribution (seed={args.seed}, n={args.n}):")
    for t in sorted(type_counts, key=lambda k: -type_counts[k]):
        print(f"  {t}: {type_counts[t]:,}")


if __name__ == "__main__":
    main()
