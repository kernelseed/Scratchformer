"""Text-classification data: AG News with a fixed train/validation split."""

from dataclasses import dataclass

import numpy as np
import torch
from datasets import load_dataset
from tokenizers import Tokenizer
from torch import Tensor
from torch.utils.data import Dataset

SPLIT_SEED = 42  # never changes, so pretraining and fine-tuning agree on the held-out rows
VAL_FRACTION = 0.05
AGNEWS_LABELS = ["World", "Sports", "Business", "Sci/Tech"]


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


class ClassificationDataset(Dataset):
    """Tokenized texts, cut to `max_len`. BERT inputs get [CLS] and [SEP]; GPT inputs do not."""

    def __init__(
        self,
        split: TextSplit,
        tokenizer: Tokenizer,
        max_len: int,
        cls_id: int | None = None,
        sep_id: int | None = None,
    ) -> None:
        prefix = [] if cls_id is None else [cls_id]
        suffix = [] if sep_id is None else [sep_id]
        room = max_len - len(prefix) - len(suffix)
        encoded = tokenizer.encode_batch(split.texts, add_special_tokens=False)
        self.ids = [prefix + e.ids[:room] + suffix for e in encoded]
        self.labels = split.labels

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[list[int], int]:
        return self.ids[index], self.labels[index]


def pad_collate(examples: list[tuple[list[int], int]], pad_id: int, multiple: int = 32) -> dict[str, Tensor]:
    """Right-pad to the longest text, rounded up so the GPU sees only a few distinct shapes."""
    longest = max(len(ids) for ids, _ in examples)
    width = -(-longest // multiple) * multiple
    input_ids = torch.full((len(examples), width), pad_id)
    padding_mask = torch.zeros(len(examples), width, dtype=torch.bool)
    for row, (ids, _) in enumerate(examples):
        input_ids[row, : len(ids)] = torch.tensor(ids)
        padding_mask[row, : len(ids)] = True
    labels = torch.tensor([label for _, label in examples])
    return {"input_ids": input_ids, "padding_mask": padding_mask, "labels": labels}
