"""Tests for the MLM collator, BERT sequence packing and the AG News split."""

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from src.data.cls_data import train_val_indices
from src.data.lm_data import PackedMLMDataset, tokenize_lines
from src.data.mlm_collator import MLMCollator
from src.train.metrics import IGNORE_INDEX

VOCAB, MASK, SPECIAL = 1000, 4, [0, 1, 2, 3, 4]


def collate(ids: torch.Tensor, seed: int = 0) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return MLMCollator(VOCAB, MASK, SPECIAL, generator=generator)([{"input_ids": r} for r in ids])


def test_masking_ratio_and_80_10_10_split():
    ids = torch.randint(5, VOCAB, (800, 256))  # about 30k selected tokens
    batch = collate(ids)
    selected = batch["labels"] != IGNORE_INDEX
    inputs, original = batch["input_ids"][selected], ids[selected]
    assert selected.float().mean().item() == pytest.approx(0.15, abs=0.005)
    assert (inputs == MASK).float().mean().item() == pytest.approx(0.8, abs=0.01)
    assert (inputs == original).float().mean().item() == pytest.approx(0.1, abs=0.01)
    is_random = (inputs != MASK) & (inputs != original)
    assert is_random.float().mean().item() == pytest.approx(0.1, abs=0.01)
    assert not torch.isin(inputs[is_random], torch.tensor(SPECIAL)).any()


def test_labels_hold_originals_and_other_tokens_are_untouched():
    ids = torch.randint(5, VOCAB, (8, 64))
    before = ids.clone()
    batch = collate(ids)
    selected = batch["labels"] != IGNORE_INDEX
    assert torch.equal(ids, before)
    assert torch.equal(batch["labels"][selected], ids[selected])
    assert torch.equal(batch["input_ids"][~selected], ids[~selected])


def test_special_tokens_are_never_selected():
    ids = torch.randint(0, 5, (50, 64))
    batch = collate(ids)
    assert (batch["labels"] == IGNORE_INDEX).all()
    assert torch.equal(batch["input_ids"], ids)


def test_generator_makes_masks_reproducible():
    ids = torch.randint(5, VOCAB, (4, 64))
    assert torch.equal(collate(ids, seed=1)["labels"], collate(ids, seed=1)["labels"])
    assert not torch.equal(collate(ids, seed=1)["labels"], collate(ids, seed=2)["labels"])


def test_packed_sequences_are_wrapped_in_cls_and_sep():
    data = PackedMLMDataset(np.arange(10, 30, dtype=np.int32), seq_len=8, cls_id=2, sep_id=3)
    assert [data[i]["input_ids"].tolist() for i in range(len(data))] == [
        [2, *range(10, 16), 3],
        [2, *range(16, 22), 3],
        [2, *range(22, 28), 3],
    ]


def test_tokenize_lines_appends_end_id():
    tokenizer = Tokenizer(models.WordLevel({"a": 0, "b": 1, "[SEP]": 2}, unk_token="a"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    assert tokenize_lines(["a b", "b"], tokenizer).tolist() == [0, 1, 1]
    assert tokenize_lines(["a b", "b"], tokenizer, end_id=2, chunk=1).tolist() == [0, 1, 2, 1, 2]


def test_split_is_disjoint_complete_and_stable():
    train, val = train_val_indices(1000)
    assert len(val) == 50
    assert sorted([*train, *val]) == list(range(1000))
    assert np.array_equal(val, train_val_indices(1000)[1])
