"""Tests for BERTModel: shapes, bidirectionality, padding, segments and overfitting."""

from dataclasses import replace

import pytest
import torch

from src.model.bert import BERTModel
from src.train.metrics import IGNORE_INDEX, evaluate_mlm, mlm_loss


@pytest.fixture
def bert_cfg(cfg):
    return replace(cfg, type_vocab_size=2)


def masked_batch():
    ids = torch.randint(5, 100, (4, 16))
    selected = torch.rand(ids.shape) < 0.3
    return {
        "input_ids": ids.masked_fill(selected, 4),
        "labels": ids.masked_fill(~selected, IGNORE_INDEX),
    }


def test_shapes_and_weight_tying(bert_cfg):
    model = BERTModel(bert_cfg)
    ids = torch.randint(0, 100, (2, 16))
    hidden = model.encode(ids)
    assert hidden.shape == (2, 16, bert_cfg.d_model)
    assert model(ids).shape == (2, 16, bert_cfg.vocab_size)
    assert model.pool(hidden).shape == (2, bert_cfg.d_model)
    assert model.mlm_head.decoder.weight is model.embeddings.token.weight


def test_later_token_changes_all_earlier_outputs(bert_cfg):
    model = BERTModel(bert_cfg).eval()
    ids = torch.randint(0, 100, (2, 16))
    changed = ids.clone()
    changed[:, -1] = (changed[:, -1] + 1) % 100
    diff = (model.encode(ids) - model.encode(changed))[:, :-1].abs().amax(dim=-1)
    assert (diff > 1e-5).all()


def test_extra_padding_does_not_change_real_tokens(bert_cfg):
    model = BERTModel(bert_cfg).eval()
    ids = torch.randint(0, 100, (2, 10))
    padded = torch.cat([ids, torch.zeros(2, 6, dtype=torch.long)], dim=1)
    mask = torch.arange(16).expand(2, 16) < 10
    torch.testing.assert_close(model(padded, mask)[:, :10], model(ids), atol=1e-5, rtol=0)


def test_segment_embeddings(cfg, bert_cfg):
    model = BERTModel(bert_cfg).eval()
    ids = torch.randint(0, 100, (2, 16))
    assert torch.equal(model(ids), model(ids, segment_ids=torch.zeros_like(ids)))
    assert not torch.allclose(model(ids), model(ids, segment_ids=torch.ones_like(ids)), atol=1e-4)
    with pytest.raises(ValueError, match="type_vocab_size"):
        BERTModel(cfg)(ids, segment_ids=ids)


def test_mlm_loss_matches_full_logits(bert_cfg):
    model = BERTModel(bert_cfg).eval()
    batch = masked_batch()
    full = torch.nn.functional.cross_entropy(
        model(batch["input_ids"]).flatten(0, 1), batch["labels"].flatten(), ignore_index=IGNORE_INDEX
    )
    torch.testing.assert_close(mlm_loss(model, batch), full)


def test_mlm_loss_without_masked_tokens_is_zero(bert_cfg):
    ids = torch.randint(5, 100, (2, 16))
    batch = {"input_ids": ids, "labels": torch.full_like(ids, IGNORE_INDEX)}
    assert mlm_loss(BERTModel(bert_cfg), batch).item() == 0.0


def test_overfits_one_batch(bert_cfg):
    model = BERTModel(replace(bert_cfg, dropout=0.0))
    batch = masked_batch()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(200):
        optimizer.zero_grad()
        loss = mlm_loss(model, batch)
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05
    assert evaluate_mlm(model.eval(), [batch], torch.device("cpu"))["val_mlm_acc"] == 1.0
