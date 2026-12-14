"""GPT-style decoder-only language model."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.model.config import ModelConfig
from src.model.embeddings import TransformerEmbeddings
from src.model.layers import TransformerBlock, init_weights


class GPTModel(nn.Module):
    """Causal Transformer with a next-token head tied to the token embedding."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embeddings = TransformerEmbeddings(cfg)
        self.blocks = nn.ModuleList(TransformerBlock(cfg, causal=True) for _ in range(cfg.n_layers))
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embeddings.token.weight
        init_weights(self, cfg.n_layers)

    def encode(self, ids: Tensor, padding_mask: Tensor | None = None) -> Tensor:
        """Return final hidden states (B, T, D), without the LM head."""
        x = self.embeddings(ids)
        for block in self.blocks:
            x = block(x, padding_mask)
        return self.final_norm(x)

    def forward(self, ids: Tensor, padding_mask: Tensor | None = None) -> Tensor:
        """Return next-token logits (B, T, vocab_size)."""
        return self.lm_head(self.encode(ids, padding_mask))

    @torch.no_grad()
    def generate(
        self,
        ids: Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> Tensor:
        """Extend (B, T) prompts by sampling. `temperature=0` means greedy decoding.

        Only the last `max_seq_len` tokens are used as context.
        """
        if ids.shape[1] == 0:
            raise ValueError("the prompt must contain at least one token")
        was_training = self.training
        self.eval()
        for _ in range(max_new_tokens):
            hidden = self.encode(ids[:, -self.cfg.max_seq_len :])
            logits = self.lm_head(hidden[:, -1])
            if temperature == 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = filter_logits(logits / temperature, top_k, top_p)
                next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            ids = torch.cat([ids, next_id], dim=1)
        self.train(was_training)
        return ids


def filter_logits(logits: Tensor, top_k: int | None = None, top_p: float | None = None) -> Tensor:
    """Set logits outside the top-k tokens and the top-p nucleus to -inf.

    The nucleus is the smallest set of most likely tokens whose probability reaches `top_p`.
    The most likely token is always kept.
    """
    if top_k is not None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        kth_best = logits.topk(min(top_k, logits.shape[-1]), dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth_best, float("-inf"))
    if top_p is not None:
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        sorted_logits, order = logits.sort(dim=-1, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        # Drop a token if the tokens ranked above it already reach top_p.
        drop_sorted = probs.cumsum(dim=-1) - probs >= top_p
        drop_sorted[:, 0] = False
        drop = torch.zeros_like(drop_sorted).scatter(1, order, drop_sorted)
        logits = logits.masked_fill(drop, float("-inf"))
    return logits
