"""Hyperparameters shared by every Transformer variant."""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Core architecture settings. Defaults are the spec's "small" model."""

    vocab_size: int = 50257  # GPT-2 BPE
    type_vocab_size: int = 0  # number of segment types (BERT); 0 = no segment embeddings
    n_layers: int = 6
    d_model: int = 384
    n_heads: int = 6
    d_ff: int = 1536
    max_seq_len: int = 256
    dropout: float = 0.1
    use_sdpa: bool = False  # use PyTorch's fused attention instead of the manual one

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
