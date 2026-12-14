"""Tests for GPTModel: shapes, leakage, padding, overfitting and sampling."""

import math
from dataclasses import replace

import pytest
import torch

from src.model.gpt import GPTModel, filter_logits
from src.train.metrics import lm_loss


def test_logits_shape_and_weight_tying(cfg):
    model = GPTModel(cfg)
    assert model(torch.randint(0, 100, (2, 16))).shape == (2, 16, cfg.vocab_size)
    assert model.lm_head.weight is model.embeddings.token.weight


def test_initial_loss_is_near_uniform(cfg):
    model = GPTModel(cfg).eval()
    ids = torch.randint(0, 100, (8, 33))
    loss = lm_loss(model, {"input_ids": ids[:, :-1], "labels": ids[:, 1:]})
    assert loss.item() == pytest.approx(math.log(cfg.vocab_size), abs=0.2)


@pytest.mark.parametrize("t", [0, 7, 14])
def test_future_tokens_do_not_change_past_logits(cfg, t):
    model = GPTModel(cfg).eval()
    ids = torch.randint(0, 100, (2, 16))
    changed = ids.clone()
    changed[:, t + 1] = (changed[:, t + 1] + 1) % 100
    before, after = model(ids), model(changed)
    torch.testing.assert_close(before[:, : t + 1], after[:, : t + 1], atol=1e-6, rtol=0)
    assert not torch.allclose(before[:, t + 1], after[:, t + 1], atol=1e-5)


def test_extra_padding_does_not_change_real_logits(cfg):
    model = GPTModel(cfg).eval()
    ids = torch.randint(0, 100, (2, 10))
    padded = torch.cat([ids, torch.zeros(2, 6, dtype=torch.long)], dim=1)
    mask = torch.arange(16).expand(2, 16) < 10
    torch.testing.assert_close(model(padded, mask)[:, :10], model(ids), atol=1e-5, rtol=0)


def test_overfits_one_batch(cfg):
    model = GPTModel(replace(cfg, dropout=0.0))
    ids = torch.randint(0, 100, (4, 17))
    batch = {"input_ids": ids[:, :-1], "labels": ids[:, 1:]}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(200):
        optimizer.zero_grad()
        loss = lm_loss(model, batch)
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05


def test_too_long_input_raises(cfg):
    with pytest.raises(ValueError, match="max_seq_len"):
        GPTModel(cfg)(torch.zeros(1, cfg.max_seq_len + 1, dtype=torch.long))


def test_generate_extends_prompt_past_context_window(cfg):
    model = GPTModel(cfg)
    prompt = torch.randint(0, 100, (2, 5))
    out = model.generate(prompt, max_new_tokens=40, top_k=10, top_p=0.9)
    assert out.shape == (2, 45)
    assert torch.equal(out[:, :5], prompt)
    assert model.training  # mode is restored


def test_greedy_equals_top_k_one(cfg):
    model = GPTModel(cfg)
    prompt = torch.randint(0, 100, (2, 5))
    greedy = model.generate(prompt, 10, temperature=0)
    assert torch.equal(greedy, model.generate(prompt, 10, top_k=1))


def test_filter_logits():
    logits = torch.tensor([[0.15, 0.5, 0.05, 0.3]]).log()
    kept = lambda **kw: filter_logits(logits, **kw).isfinite()[0].tolist()  # noqa: E731
    assert kept(top_k=2) == [False, True, False, True]
    assert kept(top_p=0.7) == [False, True, False, True]
    assert kept(top_p=0.01) == [False, True, False, False]
    assert kept() == [True] * 4
