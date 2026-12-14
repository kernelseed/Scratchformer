"""Text-classification data: AG News with a fixed train/validation split."""

from dataclasses import dataclass

import numpy as np
from datasets import load_dataset

SPLIT_SEED = 42  # never changes, so pretraining and fine-tuning agree on the held-out rows
VAL_FRACTION = 0.05


@dataclass
class TextSplit:
    """Texts with their integer labels."""

    texts: list[str]
    labels: list[int]


def train_val_indices(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Split range(n) into sorted, disjoint train (95%) and validation (5%) indices."""
    order = np.random.default_rng(SPLIT_SEED).permutation(n)
    n_val = int(n * VAL_FRACTION)
    return np.sort(order[n_val:]), np.sort(order[:n_val])


def load_agnews() -> dict[str, TextSplit]:
    """Return AG News as "train", "val" (held out from train) and "test"."""
    data = load_dataset("fancyzhx/ag_news")
    texts, labels = list(data["train"]["text"]), list(data["train"]["label"])
    splits = {"test": TextSplit(list(data["test"]["text"]), list(data["test"]["label"]))}
    for name, index in zip(("train", "val"), train_val_indices(len(texts))):
        splits[name] = TextSplit([texts[i] for i in index], [labels[i] for i in index])
    return splits
