"""Tests for mask construction and multi-head self-attention."""

from dataclasses import replace

import pytest
import torch

from src.model.attention import MultiHeadSelfAttention, build_attention_mask
from src.model.config import ModelConfig

INF = float("inf")
CAUSAL = pytest.mark.parametrize("causal", [True, False], ids=["causal", "bidirectional"])


def test_no_mask_when_nothing_to_hide():
    assert build_attention_mask(4, causal=False) is None


def test_causal_mask_values():
    mask = build_attention_mask(3, causal=True)
    expected = torch.tensor([[0.0, -INF, -INF], [0.0, 0.0, -INF], [0.0, 0.0, 0.0]])
    assert torch.equal(mask[0, 0], expected)


def test_padding_mask_hides_padding_keys_except_self():
    mask = build_attention_mask(3, causal=False, padding_mask=torch.tensor([[1, 1, 0]]))
    expected = torch.tensor([[0.0, 0.0, -INF], [0.0, 0.0, -INF], [0.0, 0.0, 0.0]])
    assert torch.equal(mask[0, 0], expected)


def test_causal_and_padding_masks_combine():
    mask = build_attention_mask(3, causal=True, padding_mask=torch.tensor([[0, 1, 1]]))
    expected = torch.tensor([[0.0, -INF, -INF], [-INF, 0.0, -INF], [-INF, 0.0, 0.0]])
    assert torch.equal(mask[0, 0], expected)


@CAUSAL
@pytest.mark.parametrize("use_sdpa", [True, False], ids=["sdpa", "manual"])
def test_output_shape(cfg, causal, use_sdpa):
    attn = MultiHeadSelfAttention(replace(cfg, use_sdpa=use_sdpa), causal=causal)
    x = torch.randn(2, 16, cfg.d_model)
    assert attn(x, torch.ones(2, 16)).shape == x.shape


@CAUSAL
@pytest.mark.parametrize("padded", [True, False], ids=["padded", "unpadded"])
def test_manual_matches_sdpa(cfg, causal, padded):
    manual = MultiHeadSelfAttention(cfg, causal=causal).eval()
    fast = MultiHeadSelfAttention(replace(cfg, use_sdpa=True), causal=causal).eval()
    fast.load_state_dict(manual.state_dict())

    padding_mask = None
    if padded:
        padding_mask = torch.ones(2, 16, dtype=torch.bool)
        padding_mask[0, 10:] = False

    x = torch.randn(2, 16, cfg.d_model)
    x_manual, x_fast = x.clone().requires_grad_(), x.clone().requires_grad_()
    out_manual, out_fast = manual(x_manual, padding_mask), fast(x_fast, padding_mask)
    torch.testing.assert_close(out_manual, out_fast, atol=1e-5, rtol=0)

    out_manual.pow(2).sum().backward()
    out_fast.pow(2).sum().backward()
    torch.testing.assert_close(x_manual.grad, x_fast.grad, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("use_sdpa", [True, False], ids=["sdpa", "manual"])
def test_attention_dropout_only_in_training(cfg, use_sdpa):
    attn = MultiHeadSelfAttention(replace(cfg, dropout=0.5, use_sdpa=use_sdpa), causal=False)
    x = torch.randn(2, 16, cfg.d_model)
    assert not torch.equal(attn(x), attn(x))
    attn.eval()
    assert torch.equal(attn(x), attn(x))


def test_invalid_config_raises():
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(d_model=30, n_heads=4)
    with pytest.raises(ValueError, match="dropout"):
        ModelConfig(dropout=1.0)
