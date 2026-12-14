"""Input embeddings."""

import torch
from torch import Tensor, nn

from src.model.config import ModelConfig


class TransformerEmbeddings(nn.Module):
    """Token + learned position (+ segment, if `type_vocab_size` > 0) embeddings, then dropout."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.max_seq_len = cfg.max_seq_len
        self.token = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.position = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.segment = (
            nn.Embedding(cfg.type_vocab_size, cfg.d_model) if cfg.type_vocab_size > 0 else None
        )
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, ids: Tensor, segment_ids: Tensor | None = None) -> Tensor:
        """Map (B, T) token ids to (B, T, D) vectors. `segment_ids` default to all zeros."""
        T = ids.shape[1]
        if T > self.max_seq_len:
            raise ValueError(f"sequence length {T} exceeds max_seq_len {self.max_seq_len}")
        positions = torch.arange(T, device=ids.device)
        x = self.token(ids) + self.position(positions)
        if self.segment is not None:
            x = x + self.segment(torch.zeros_like(ids) if segment_ids is None else segment_ids)
        elif segment_ids is not None:
            raise ValueError("segment_ids given, but type_vocab_size is 0")
        return self.dropout(x)
