"""Tests for LM data packing, the LR schedule, the unigram baseline and the Trainer."""

import itertools
import math
from functools import partial

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from scripts.ablate_gpt import VARIANTS, variant_config
from src.data.lm_data import PackedLMDataset, ResumableBatchSampler
from src.model.config import ModelConfig
from src.model.gpt import GPTModel
from src.train.metrics import evaluate_lm, lm_loss, unigram_loss
from src.train.trainer import TrainConfig, Trainer, lr_at, resolve_amp_dtype
from src.utils.logging import RunLogger


def test_blocks_predict_every_token_once():
    data = PackedLMDataset(np.arange(34, dtype=np.int32), seq_len=8)
    assert len(data) == 4
    assert torch.cat([data[i]["input_ids"] for i in range(4)]).tolist() == list(range(32))
    assert torch.cat([data[i]["labels"] for i in range(4)]).tolist() == list(range(1, 33))


def test_sampler_resumes_mid_stream_and_covers_each_epoch():
    full = ResumableBatchSampler(10, batch_size=3, seed=1)
    batches = list(itertools.islice(full, 9))
    resumed = ResumableBatchSampler(10, batch_size=3, seed=1)
    resumed.start_batch = 4
    assert list(itertools.islice(resumed, 5)) == batches[4:]
    assert len(set(sum(batches[:3], []))) == 9
    assert batches[:3] != batches[3:6]


def test_unigram_loss_of_uniform_tokens():
    tokens = np.arange(50)
    assert unigram_loss(tokens, tokens, vocab_size=50) == pytest.approx(math.log(50))


def test_lr_schedule():
    cfg = TrainConfig(max_steps=100, lr=1.0, warmup_ratio=0.1, min_lr_ratio=0.1)
    lrs = [lr_at(s, cfg) for s in range(101)]
    assert lrs[0] == pytest.approx(0.1)
    assert lrs[9] == lrs[10] == pytest.approx(1.0)
    assert lrs[100] == pytest.approx(0.1)
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:]))


def make_trainer(model_cfg, path, eval_fn=None, **overrides):
    torch.manual_seed(0)
    tokens = np.random.default_rng(0).integers(0, 100, 1000).astype(np.int32)
    data = PackedLMDataset(tokens, seq_len=16)
    cfg = TrainConfig(**{"max_steps": 6, "batch_size": 4, "eval_every": 3, "log_every": 2} | overrides)
    cpu = torch.device("cpu")
    return Trainer(
        model=GPTModel(model_cfg),
        cfg=cfg,
        train_loader=DataLoader(
            data, batch_sampler=ResumableBatchSampler(len(data), cfg.batch_size, cfg.seed)
        ),
        loss_fn=lm_loss,
        eval_fn=eval_fn or partial(evaluate_lm, loader=DataLoader(data, batch_size=8), device=cpu),
        device=cpu,
        ckpt_dir=path,
        logger=RunLogger(path / "metrics.csv"),
    )


def test_resumed_run_matches_uninterrupted_run(cfg, tmp_path):
    """Dropout is on, so this also checks that RNG state and data order are restored."""
    full = make_trainer(cfg, tmp_path / "full", grad_accum=2)
    full.train()

    interrupted = make_trainer(cfg, tmp_path / "split", grad_accum=2)
    original_evaluate = interrupted.evaluate

    def crash_after_step_3():
        if interrupted.step == 6:
            raise KeyboardInterrupt
        return original_evaluate()

    interrupted.evaluate = crash_after_step_3
    with pytest.raises(KeyboardInterrupt):
        interrupted.train()

    resumed = make_trainer(cfg, tmp_path / "split", grad_accum=2)
    resumed.resume()
    assert resumed.step == 3
    resumed.train()
    for a, b in zip(full.model.parameters(), resumed.model.parameters()):
        assert torch.equal(a, b)


def test_gradient_accumulation_matches_large_batch(cfg, tmp_path):
    cfg.dropout = 0.0
    big = make_trainer(cfg, tmp_path / "big", batch_size=8, grad_accum=1, max_steps=1)
    small = make_trainer(cfg, tmp_path / "small", batch_size=4, grad_accum=2, max_steps=1)
    big.train()
    small.train()
    for a, b in zip(big.model.parameters(), small.model.parameters()):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=0)


def test_early_stopping_keeps_best_checkpoint(cfg, tmp_path):
    losses = iter([5.0, 3.0, 4.0, 4.0, 1.0])
    trainer = make_trainer(
        cfg, tmp_path, eval_fn=lambda model: {"val_loss": next(losses)}, max_steps=50, eval_every=1, patience=2
    )
    trainer.train()
    assert trainer.step == 3
    assert torch.load(tmp_path / "best.pt", weights_only=True)["step"] == 1


def test_resolve_amp_dtype():
    cpu, mps = torch.device("cpu"), torch.device("mps")
    assert resolve_amp_dtype(cpu, "fp16") is None
    assert resolve_amp_dtype(mps, "off") is None
    assert resolve_amp_dtype(mps, "auto") == torch.float16
    assert resolve_amp_dtype(mps, "bf16") == torch.bfloat16
    with pytest.raises(ValueError, match="amp"):
        resolve_amp_dtype(cpu, "fp8")


@pytest.mark.parametrize("name", VARIANTS)
def test_ablations_are_valid_and_see_equal_tokens(name):
    raw = variant_config(name, steps=10)
    model, train = ModelConfig(**raw["model"]), TrainConfig(**raw["train"])
    assert model.max_seq_len * train.batch_size * train.grad_accum * train.max_steps == 8192 * 10
