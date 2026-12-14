"""Feed-forward network, Transformer block and weight initialisation."""

import math

import torch.nn.functional as F
from torch import Tensor, nn

from src.model.attention import MultiHeadSelfAttention
from src.model.config import ModelConfig


class FeedForward(nn.Module):
    """Position-wise MLP: Linear(D, d_ff) -> GELU -> Linear(d_ff, D) -> Dropout."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.in_proj = nn.Linear(cfg.d_model, cfg.d_ff)
        self.out_proj = nn.Linear(cfg.d_ff, cfg.d_model)
        self.out_proj.is_residual_proj = True  # read by init_weights
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.out_proj(F.gelu(self.in_proj(x))))


class TransformerBlock(nn.Module):
    """Pre-LayerNorm block: x = x + Attn(LN(x)); x = x + FFN(LN(x))."""

    def __init__(self, cfg: ModelConfig, causal: bool) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadSelfAttention(cfg, causal=causal)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.ffn_norm = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg)

    def forward(self, x: Tensor, padding_mask: Tensor | None = None) -> Tensor:
        x = x + self.attn_dropout(self.attn(self.attn_norm(x), padding_mask))
        return x + self.ffn(self.ffn_norm(x))


def init_weights(model: nn.Module, n_layers: int, std: float = 0.02) -> None:
    """Apply GPT-2 style initialisation in place.

    Linear and Embedding weights are drawn from N(0, std) and biases are zeroed. Layers
    that write into the residual stream use std / sqrt(2 * n_layers), since each block adds
    two such terms; this keeps the stream's variance independent of depth.
    """
    for module in model.modules():
        if isinstance(module, nn.Linear):
            is_residual = getattr(module, "is_residual_proj", False)
            layer_std = std / math.sqrt(2 * n_layers) if is_residual else std
            nn.init.normal_(module.weight, mean=0.0, std=layer_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
