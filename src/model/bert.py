"""BERT-style bidirectional encoder."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.model.config import ModelConfig
from src.model.embeddings import TransformerEmbeddings
from src.model.layers import TransformerBlock, init_weights


class MLMHead(nn.Module):
    """Predicts the original token: Linear -> GELU -> LayerNorm -> decoder tied to the embedding."""

    def __init__(self, cfg: ModelConfig, token_embedding: nn.Embedding) -> None:
        super().__init__()
        self.dense = nn.Linear(cfg.d_model, cfg.d_model)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.decoder = nn.Linear(cfg.d_model, cfg.vocab_size)
        self.decoder.weight = token_embedding.weight

    def forward(self, hidden: Tensor) -> Tensor:
        """Map (..., D) to (..., vocab_size)."""
        return self.decoder(self.norm(F.gelu(self.dense(hidden))))


class BERTModel(nn.Module):
    """Bidirectional Transformer with a masked-LM head and a [CLS] pooler.

    Built from the same blocks as `GPTModel`. The pooler gets no gradient from masked-LM
    training, so it stays at its random initialisation until fine-tuning.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embeddings = TransformerEmbeddings(cfg)
        self.blocks = nn.ModuleList(TransformerBlock(cfg, causal=False) for _ in range(cfg.n_layers))
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.mlm_head = MLMHead(cfg, self.embeddings.token)
        self.pooler = nn.Linear(cfg.d_model, cfg.d_model)
        init_weights(self, cfg.n_layers)

    def encode(
        self, ids: Tensor, padding_mask: Tensor | None = None, segment_ids: Tensor | None = None
    ) -> Tensor:
        """Return final hidden states (B, T, D)."""
        x = self.embeddings(ids, segment_ids)
        for block in self.blocks:
            x = block(x, padding_mask)
        return self.final_norm(x)

    def forward(
        self, ids: Tensor, padding_mask: Tensor | None = None, segment_ids: Tensor | None = None
    ) -> Tensor:
        """Return masked-LM logits (B, T, vocab_size)."""
        return self.mlm_head(self.encode(ids, padding_mask, segment_ids))

    def pool(self, hidden: Tensor) -> Tensor:
        """Summarise a sequence as (B, D) from its first token, [CLS]."""
        return torch.tanh(self.pooler(hidden[:, 0]))
