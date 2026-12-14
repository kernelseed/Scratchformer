"""Tests for FeedForward, TransformerBlock stacks and weight initialisation."""

import math
from dataclasses import replace

import pytest
import torch
from torch import nn

from src.model.config import ModelConfig
from src.model.layers import FeedForward, TransformerBlock, init_weights

CAUSAL = pytest.mark.parametrize("causal", [True, False], ids=["causal", "bidirectional"])
SDPA = pytest.mark.parametrize("use_sdpa", [True, False], ids=["sdpa", "manual"])


def make_stack(cfg: ModelConfig, causal: bool) -> nn.ModuleList:
    return nn.ModuleList(TransformerBlock(cfg, causal=causal) for _ in range(cfg.n_layers)).eval()


def run(stack: nn.ModuleList, x: torch.Tensor, padding_mask=None) -> torch.Tensor:
    for block in stack:
        x = block(x, padding_mask)
    return x


def test_feed_forward_shape(cfg):
    x = torch.randn(2, 16, cfg.d_model)
    assert FeedForward(cfg)(x).shape == x.shape


@CAUSAL
def test_block_shape(cfg, causal):
    x = torch.randn(2, 16, cfg.d_model)
    assert TransformerBlock(cfg, causal=causal)(x).shape == x.shape


@SDPA
@pytest.mark.parametrize("t", [0, 7, 14])
def test_causal_stack_does_not_leak_future(cfg, use_sdpa, t):
    stack = make_stack(replace(cfg, use_sdpa=use_sdpa), causal=True)
    x = torch.randn(2, 16, cfg.d_model)
    changed = x.clone()
    changed[:, t + 1 :] = torch.randn_like(changed[:, t + 1 :])
    before, after = run(stack, x), run(stack, changed)
    torch.testing.assert_close(before[:, : t + 1], after[:, : t + 1], atol=1e-6, rtol=0)
    assert not torch.allclose(before[:, t + 1 :], after[:, t + 1 :], atol=1e-3)


@SDPA
def test_bidirectional_stack_sees_future(cfg, use_sdpa):
    stack = make_stack(replace(cfg, use_sdpa=use_sdpa), causal=False)
    x = torch.randn(2, 16, cfg.d_model)
    changed = x.clone()
    changed[:, -1] = torch.randn_like(changed[:, -1])
    diff = (run(stack, x) - run(stack, changed))[:, :-1].abs().amax(dim=-1)
    assert (diff > 1e-4).all()


@CAUSAL
@SDPA
def test_extra_padding_does_not_change_real_tokens(cfg, causal, use_sdpa):
    stack = make_stack(replace(cfg, use_sdpa=use_sdpa), causal=causal)
    x = torch.randn(2, 10, cfg.d_model)
    padded = torch.cat([x, torch.randn(2, 6, cfg.d_model)], dim=1)
    mask = torch.zeros(2, 16, dtype=torch.bool)
    mask[:, :10] = True
    torch.testing.assert_close(run(stack, padded, mask)[:, :10], run(stack, x), atol=1e-5, rtol=0)


@CAUSAL
@SDPA
def test_left_and_full_padding_produce_no_nan(cfg, causal, use_sdpa):
    stack = make_stack(replace(cfg, use_sdpa=use_sdpa), causal=causal)
    mask = torch.ones(2, 16, dtype=torch.bool)
    mask[0, :5] = False  # left padding
    mask[1] = False  # nothing but padding
    x = torch.randn(2, 16, cfg.d_model, requires_grad=True)
    out = run(stack, x, mask)
    out.sum().backward()
    assert out.isfinite().all()
    assert x.grad.isfinite().all()


def test_block_dropout_only_in_training(cfg):
    block = TransformerBlock(cfg, causal=False)
    x = torch.randn(2, 16, cfg.d_model)
    assert not torch.equal(block(x), block(x))
    block.eval()
    assert torch.equal(block(x), block(x))


def test_init_weights_scales_residual_projections():
    cfg = ModelConfig()
    block = TransformerBlock(cfg, causal=True)
    init_weights(block, n_layers=cfg.n_layers)
    residual_std = 0.02 / math.sqrt(2 * cfg.n_layers)

    for layer, std in [
        (block.attn.qkv, 0.02),
        (block.ffn.in_proj, 0.02),
        (block.attn.out_proj, residual_std),
        (block.ffn.out_proj, residual_std),
    ]:
        assert layer.weight.std().item() == pytest.approx(std, rel=0.03)
        assert layer.weight.mean().item() == pytest.approx(0.0, abs=std * 0.03)
        assert not layer.bias.any()
