#!/usr/bin/env python3
"""
Shared utilities for experiment scripts.

IncrementalResults: Save results after each config/task iteration.
Prevents losing hours of work when a script crashes mid-run.
"""

import json
import os
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class IncrementalResults:
    """Save experiment results incrementally — after each config/task completes.

    Usage:
        results = IncrementalResults("results/vtab_c3_results.json")

        for config_name in configs:
            # Check if already done (for resume)
            if results.has_result(config_name, task_name):
                print(f"Skipping {config_name}/{task_name} — already done")
                continue

            # ... run experiment ...

            results.add(config_name, task_name, {
                "accuracy": 0.95,
                "params": 12345,
                "wall_time": 300.5,
            })
            # Automatically saved to disk after add()

        # Get summary
        print(results.summary())
    """

    def __init__(self, filepath, metadata=None):
        """
        Args:
            filepath: Path to JSON file for saving results
            metadata: Optional dict of experiment-level metadata (model, date, etc.)
        """
        self.filepath = filepath
        self.metadata = metadata or {}
        self.results = []
        self._load_existing()

    def _load_existing(self):
        """Load existing results if file exists (for resume support)."""
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath) as f:
                    data = json.load(f)
                if isinstance(data, dict) and "results" in data:
                    self.results = data["results"]
                    self.metadata.update(data.get("metadata", {}))
                elif isinstance(data, list):
                    self.results = data
                logger.info(f"Resumed from {self.filepath}: {len(self.results)} existing results")
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning(f"Could not load {self.filepath}: {e}. Starting fresh.")
                self.results = []

    def has_result(self, config_name, task_name=None):
        """Check if a result already exists (for skip-on-resume)."""
        for r in self.results:
            if r.get("config") == config_name:
                if task_name is None or r.get("task") == task_name:
                    return True
        return False

    def add(self, config_name, task_name, metrics, **extra):
        """Add a result and immediately save to disk."""
        entry = {
            "config": config_name,
            "task": task_name,
            "timestamp": datetime.now().isoformat(),
            **metrics,
            **extra,
        }
        self.results.append(entry)
        self._save()
        logger.info(f"Saved result: {config_name}/{task_name} -> {self.filepath}")

    def _save(self):
        """Write results to disk (atomic via tmp file)."""
        os.makedirs(os.path.dirname(self.filepath) or ".", exist_ok=True)
        tmp = self.filepath + ".tmp"
        with open(tmp, "w") as f:
            json.dump({
                "metadata": self.metadata,
                "results": self.results,
                "last_updated": datetime.now().isoformat(),
            }, f, indent=2)
        os.replace(tmp, self.filepath)  # atomic rename

    def summary(self):
        """Return a formatted summary of all results."""
        if not self.results:
            return "No results yet."
        lines = [f"Results ({len(self.results)} entries):"]
        for r in self.results:
            cfg = r.get("config", "?")
            task = r.get("task", "?")
            # Find the main metric (accuracy, pearson, matthews_correlation, f1, etc.)
            metric_keys = [k for k in r.keys() if k not in ("config", "task", "timestamp", "params", "wall_time", "seed")]
            metric_str = ", ".join(f"{k}={r[k]}" for k in metric_keys[:3])
            lines.append(f"  {cfg}/{task}: {metric_str}")
        return "\n".join(lines)
