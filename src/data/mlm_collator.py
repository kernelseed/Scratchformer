"""Masked-LM batching: the BERT 15% / 80-10-10 masking rule."""

import torch
from torch import Tensor

from src.train.metrics import IGNORE_INDEX


class MLMCollator:
    """Stacks equal-length sequences and masks them for masked-LM training.

    Each non-special token is selected with probability `mask_prob`. Selected tokens become
    [MASK] (80%), a random non-special token (10%) or stay unchanged (10%). Labels hold the
    original id at selected positions and IGNORE_INDEX elsewhere.

    Pass a seeded `generator` for fixed masks. The default is PyTorch's global RNG, which the
    Trainer saves and restores.
    """

    def __init__(
        self,
        vocab_size: int,
        mask_id: int,
        special_ids: list[int],
        mask_prob: float = 0.15,
        generator: torch.Generator | None = None,
    ) -> None:
        self.mask_id = mask_id
        self.mask_prob = mask_prob
        self.generator = generator
        self.is_special = torch.zeros(vocab_size, dtype=torch.bool)
        self.is_special[special_ids] = True
        self.regular_ids = (~self.is_special).nonzero().squeeze(1)

    def __call__(self, examples: list[dict[str, Tensor]]) -> dict[str, Tensor]:
        ids = torch.stack([example["input_ids"] for example in examples])
        selected = (self._rand(ids) < self.mask_prob) & ~self.is_special[ids]
        labels = ids.masked_fill(~selected, IGNORE_INDEX)

        action = self._rand(ids)
        use_mask = selected & (action < 0.8)
        use_random = selected & (action >= 0.8) & (action < 0.9)
        pick = torch.randint(len(self.regular_ids), ids.shape, generator=self.generator)
        inputs = ids.masked_fill(use_mask, self.mask_id)
        inputs = torch.where(use_random, self.regular_ids[pick], inputs)
        return {"input_ids": inputs, "labels": labels}

    def _rand(self, like: Tensor) -> Tensor:
        return torch.rand(like.shape, generator=self.generator)
