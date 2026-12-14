"""Shared fixtures."""

import pytest

from src.model.config import ModelConfig
from src.utils.seed import set_seed


@pytest.fixture(autouse=True)
def _seed() -> None:
    set_seed(0)


@pytest.fixture
def cfg() -> ModelConfig:
    """A tiny config that keeps CPU tests fast."""
    return ModelConfig(
        vocab_size=100, n_layers=3, d_model=32, n_heads=4, d_ff=64, max_seq_len=32, dropout=0.1
    )
