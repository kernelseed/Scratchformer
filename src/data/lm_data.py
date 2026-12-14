"""Language-model pretraining data: text -> token stream -> fixed-length blocks."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from tokenizers import Tokenizer
from torch import Tensor
from torch.utils.data import Dataset, Sampler

CACHE_DIR = Path("data_cache")
WIKITEXT = {"wikitext-2": "wikitext-2-raw-v1", "wikitext-103": "wikitext-103-raw-v1"}


def load_wikitext(name: str, split: str) -> list[str]:
    """Return the non-empty lines of a raw WikiText split."""
    rows = load_dataset("Salesforce/wikitext", WIKITEXT[name], split=split)
    return [line for line in rows["text"] if line]


def tokenize_lines(
    lines: list[str], tokenizer: Tokenizer, end_id: int | None = None, chunk: int = 10_000
) -> np.ndarray:
    """Encode lines into one contiguous int32 token stream, with `end_id` after each if given."""
    parts = []
    end = [] if end_id is None else [end_id]
    for start in range(0, len(lines), chunk):
        for enc in tokenizer.encode_batch(lines[start : start + chunk], add_special_tokens=False):
            parts.append(np.asarray(enc.ids + end, dtype=np.int32))
    return np.concatenate(parts)


def wikitext_tokens(name: str, split: str, tokenizer_name: str) -> np.ndarray:
    """Token stream of a WikiText split, cached on disk after the first call."""
    path = CACHE_DIR / f"{name}_{split}_{tokenizer_name}.npy"
    if not path.exists():
        tokens = tokenize_lines(load_wikitext(name, split), Tokenizer.from_pretrained(tokenizer_name))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, tokens)
        tmp.replace(path)
    return np.load(path)


class PackedLMDataset(Dataset):
    """Contiguous blocks of `seq_len` inputs with targets shifted by one token.

    Neighbouring blocks share one token, so every token except the first is predicted exactly
    once. A trailing partial block is dropped.
    """

    def __init__(self, tokens: np.ndarray, seq_len: int) -> None:
        self.tokens = tokens
        self.seq_len = seq_len
        self.n_blocks = (len(tokens) - 1) // seq_len
        if self.n_blocks < 1:
            raise ValueError(f"{len(tokens)} tokens cannot fill one block of {seq_len}")

    def __len__(self) -> int:
        return self.n_blocks

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        start = index * self.seq_len
        block = torch.from_numpy(self.tokens[start : start + self.seq_len + 1].astype(np.int64))
        return {"input_ids": block[:-1], "labels": block[1:]}


class PackedMLMDataset(Dataset):
    """Full-length `[CLS] tokens [SEP]` sequences cut from a token stream, without masking."""

    def __init__(self, tokens: np.ndarray, seq_len: int, cls_id: int, sep_id: int) -> None:
        self.content_len = seq_len - 2
        n = len(tokens) // self.content_len
        if n < 1:
            raise ValueError(f"{len(tokens)} tokens cannot fill one sequence of {seq_len}")
        self.content = tokens[: n * self.content_len].reshape(n, self.content_len)
        self.cls_id, self.sep_id = cls_id, sep_id

    def __len__(self) -> int:
        return len(self.content)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        ids = np.concatenate([[self.cls_id], self.content[index], [self.sep_id]])
        return {"input_ids": torch.from_numpy(ids.astype(np.int64))}


class ResumableBatchSampler(Sampler[list[int]]):
    """Endless shuffled batches. The order depends only on the seed and the epoch.

    Set `start_batch` before iterating to continue exactly where an earlier run stopped.
    """

    def __init__(self, n_items: int, batch_size: int, seed: int) -> None:
        if n_items < batch_size:
            raise ValueError(f"{n_items} items cannot fill a batch of {batch_size}")
        self.n_items = n_items
        self.batch_size = batch_size
        self.seed = seed
        self.start_batch = 0
        self.batches_per_epoch = n_items // batch_size

    def __iter__(self) -> Iterator[list[int]]:
        epoch, batch = divmod(self.start_batch, self.batches_per_epoch)
        while True:
            order = np.random.default_rng([self.seed, epoch]).permutation(self.n_items)
            for i in range(batch, self.batches_per_epoch):
                yield order[i * self.batch_size : (i + 1) * self.batch_size].tolist()
            epoch, batch = epoch + 1, 0
