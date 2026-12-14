"""Run logging to stdout and CSV, and parameter counting."""

import csv
import time
from pathlib import Path

from torch import nn


class RunLogger:
    """Prints metrics and appends them to a long-format CSV: time, step, name, value."""

    def __init__(self, csv_path: Path) -> None:
        self.path = csv_path
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not csv_path.exists():
            self._append([["time", "step", "name", "value"]])

    def log(self, step: int, metrics: dict[str, float]) -> None:
        now = round(time.time(), 2)
        self._append([[now, step, name, value] for name, value in metrics.items()])
        print(f"step {step:>6} | " + " | ".join(f"{k} {v:.4g}" for k, v in metrics.items()), flush=True)

    def _append(self, rows: list[list]) -> None:
        with self.path.open("a", newline="") as f:
            csv.writer(f).writerows(rows)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters. Tied weights count once."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
