"""Multi-head self-attention and its mask logic.

Shape legend: B = batch, T = sequence length, H = heads, D = d_model.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.model.config import ModelConfig


def build_attention_mask(
    seq_len: int,
    causal: bool,
    padding_mask: Tensor | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor | None:
    """Build an additive attention mask: 0 where attention is allowed, -inf elsewhere.

    Args:
        seq_len: Sequence length T.
        causal: If True, position i may only attend to positions <= i.
        padding_mask: Optional (B, T) tensor, True/1 for real tokens, False/0 for padding.

    Returns:
        A mask broadcastable to (B, H, T, T), or None if nothing needs masking.
    """
    if not causal and padding_mask is None:
        return None

    allowed = torch.ones(1, 1, seq_len, seq_len, dtype=torch.bool, device=device)
    if causal:
        allowed = allowed.tril()
    if padding_mask is not None:
        # Hide padding as a key, for every query.
        allowed = allowed & padding_mask.to(device=device, dtype=torch.bool)[:, None, None, :]
        # Let every position see itself. Without this, a padding query with no visible
        # keys has an all -inf row, softmax returns NaN, and the NaN reaches real tokens
        # in the next layer. Real tokens still never attend to padding.
        allowed = allowed | torch.eye(seq_len, dtype=torch.bool, device=device)

    mask = torch.zeros(allowed.shape, dtype=dtype, device=device)
    return mask.masked_fill(~allowed, float("-inf"))


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention with a fused QKV projection.

    `causal` only changes the mask: True gives GPT attention, False gives BERT attention.
    """

    def __init__(self, cfg: ModelConfig, causal: bool) -> None:
        super().__init__()
        self.causal = causal
        self.use_sdpa = cfg.use_sdpa
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout_p = cfg.dropout

        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.out_proj.is_residual_proj = True  # read by init_weights

    def forward(self, x: Tensor, padding_mask: Tensor | None = None) -> Tensor:
        """Map (B, T, D) to (B, T, D). `padding_mask` is (B, T), True for real tokens."""
        B, T, D = x.shape
        # (B, T, 3D) -> (3, B, H, T, head_dim)
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        mask = build_attention_mask(T, self.causal, padding_mask, x.device, q.dtype)

        attend = self._sdpa_attention if self.use_sdpa else self._manual_attention
        out = attend(q, k, v, mask)  # (B, H, T, head_dim)

        out = out.transpose(1, 2).reshape(B, T, D)
        return self.out_proj(out)

    def _manual_attention(self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None) -> Tensor:
        # Scale by sqrt(head_dim) so the logits keep unit variance and softmax stays soft.
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)  # (B, H, T, T)
        if mask is not None:
            scores = scores + mask
        weights = F.softmax(scores, dim=-1)
        weights = F.dropout(weights, p=self.dropout_p, training=self.training)
        return weights @ v

    def _sdpa_attention(self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None) -> Tensor:
        dropout_p = self.dropout_p if self.training else 0.0
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p)
