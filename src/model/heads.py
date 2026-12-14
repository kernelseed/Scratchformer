"""Sequence classification on top of any backbone."""

import torch
from torch import Tensor, nn


class ClassificationHead(nn.Module):
    """Dropout -> Linear on one pooled vector per sequence.

    `pooling` is "cls" (first token, for BERT) or "last" (last real token, for GPT: the only
    position that has seen the whole text).
    """

    def __init__(self, d_model: int, n_classes: int, pooling: str, dropout: float = 0.1) -> None:
        super().__init__()
        if pooling not in ("cls", "last"):
            raise ValueError(f"unknown pooling: {pooling}")
        self.pooling = pooling
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(d_model, n_classes)
        nn.init.normal_(self.linear.weight, std=0.02)
        nn.init.zeros_(self.linear.bias)

    def forward(self, hidden: Tensor, padding_mask: Tensor) -> Tensor:
        """Map (B, T, D) hidden states to (B, n_classes) logits."""
        if self.pooling == "cls":
            pooled = hidden[:, 0]
        else:
            positions = torch.arange(hidden.shape[1], device=hidden.device)
            last = (positions * padding_mask.long()).argmax(dim=1)
            pooled = hidden[torch.arange(len(hidden), device=hidden.device), last]
        return self.linear(self.dropout(pooled))


class SequenceClassifier(nn.Module):
    """A backbone with `encode(ids, padding_mask)` plus a classification head.

    With `freeze_backbone`, only the head trains (a linear probe) and backbone dropout is off.
    """

    def __init__(
        self, backbone: nn.Module, head: ClassificationHead, freeze_backbone: bool = False
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            backbone.requires_grad_(False)

    def train(self, mode: bool = True) -> "SequenceClassifier":
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, ids: Tensor, padding_mask: Tensor) -> Tensor:
        return self.head(self.backbone.encode(ids, padding_mask), padding_mask)
