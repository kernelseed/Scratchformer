"""Evaluation metrics."""

import math
from collections.abc import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader

IGNORE_INDEX = -100  # label of positions that do not count towards the loss


def perplexity(mean_nll: float) -> float:
    """exp(mean negative log-likelihood in nats)."""
    return math.exp(mean_nll) if mean_nll < 700 else math.inf


def lm_loss(model: nn.Module, batch: dict[str, Tensor]) -> Tensor:
    """Mean next-token cross-entropy over a batch."""
    logits = model(batch["input_ids"])
    return F.cross_entropy(logits.flatten(0, 1).float(), batch["labels"].flatten())


@torch.no_grad()
def evaluate_lm(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    """Token-weighted loss and perplexity over a whole loader. The model must be in eval mode."""
    total, count = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        n = batch["labels"].numel()
        total += lm_loss(model, batch).item() * n
        count += n
    loss = total / count
    return {"val_loss": loss, "val_ppl": perplexity(loss)}


def mlm_logits_and_targets(model: nn.Module, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """Logits and targets for the masked positions only, so the costly head runs on ~15%."""
    masked = batch["labels"] != IGNORE_INDEX
    hidden = model.encode(batch["input_ids"], batch.get("padding_mask"))
    return model.mlm_head(hidden[masked]).float(), batch["labels"][masked]


def mlm_loss(model: nn.Module, batch: dict[str, Tensor]) -> Tensor:
    """Mean cross-entropy over the masked positions of a batch (0 if nothing is masked)."""
    logits, targets = mlm_logits_and_targets(model, batch)
    return F.cross_entropy(logits, targets, reduction="sum") / max(1, targets.numel())


@torch.no_grad()
def evaluate_mlm(
    model: nn.Module, loader: Iterable[dict[str, Tensor]], device: torch.device
) -> dict[str, float]:
    """Loss and accuracy over all masked tokens of a loader. The model must be in eval mode."""
    total, correct, count = 0.0, 0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits, targets = mlm_logits_and_targets(model, batch)
        total += F.cross_entropy(logits, targets, reduction="sum").item()
        correct += (logits.argmax(dim=-1) == targets).sum().item()
        count += targets.numel()
    return {"val_loss": total / count, "val_mlm_acc": correct / count}


def classification_loss(model: nn.Module, batch: dict[str, Tensor]) -> Tensor:
    """Mean cross-entropy of a `SequenceClassifier`."""
    logits = model(batch["input_ids"], batch["padding_mask"])
    return F.cross_entropy(logits.float(), batch["labels"])


def classification_scores(confusion: np.ndarray) -> dict[str, float]:
    """Accuracy and macro-F1 from a confusion matrix (rows = true, columns = predicted)."""
    correct = np.diag(confusion)
    # F1 = 2TP / (2TP + FP + FN), and the denominator is the row sum plus the column sum.
    f1 = 2 * correct / np.maximum(1, confusion.sum(axis=0) + confusion.sum(axis=1))
    return {"acc": float(correct.sum() / confusion.sum()), "macro_f1": float(f1.mean())}


@torch.no_grad()
def confusion_matrix(
    model: nn.Module, loader: Iterable[dict[str, Tensor]], device: torch.device, n_classes: int
) -> np.ndarray:
    """Count (true, predicted) pairs over a loader. The model must be in eval mode."""
    counts = np.zeros((n_classes, n_classes), dtype=np.int64)
    for batch in loader:
        logits = model(batch["input_ids"].to(device), batch["padding_mask"].to(device))
        np.add.at(counts, (batch["labels"].numpy(), logits.argmax(dim=-1).cpu().numpy()), 1)
    return counts


def evaluate_classifier(
    model: nn.Module, loader: Iterable[dict[str, Tensor]], device: torch.device, n_classes: int
) -> dict[str, float]:
    """Validation accuracy and macro-F1."""
    scores = classification_scores(confusion_matrix(model, loader, device, n_classes))
    return {f"val_{name}": value for name, value in scores.items()}


def unigram_loss(train: np.ndarray, val: np.ndarray, vocab_size: int) -> float:
    """Mean NLL of `val` under add-one-smoothed token frequencies from `train`.

    This model ignores context, so a language model must beat it to have learned anything
    beyond how common each token is.
    """
    counts = np.bincount(train, minlength=vocab_size) + 1
    log_probs = np.log(counts / counts.sum())
    return float(-log_probs[val].mean())
