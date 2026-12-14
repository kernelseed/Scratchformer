"""Tests for classification heads, data, metrics and the Hugging Face round trip."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from src.data.cls_data import pad_collate
from src.hub import ClassifierForHub, GPTForHub, classifier_for_hub, gpt_for_hub
from src.model.bert import BERTModel
from src.model.gpt import GPTModel
from src.model.heads import ClassificationHead, SequenceClassifier
from src.train.metrics import classification_loss, classification_scores, evaluate_classifier

ARCH = pytest.mark.parametrize("arch", ["bert", "gpt"])


def make_classifier(cfg, arch, freeze=False):
    backbone = {"bert": BERTModel, "gpt": GPTModel}[arch](cfg)
    head = ClassificationHead(cfg.d_model, 4, {"bert": "cls", "gpt": "last"}[arch], cfg.dropout)
    return SequenceClassifier(backbone, head, freeze)


def make_batch(n=8):
    rng = np.random.default_rng(0)
    examples = [(rng.integers(1, 100, rng.integers(3, 20)).tolist(), i % 4) for i in range(n)]
    return pad_collate(examples, pad_id=0, multiple=8)


def test_pad_collate():
    batch = pad_collate([([5, 6, 7], 1), ([8], 3)], pad_id=0, multiple=4)
    assert batch["input_ids"].tolist() == [[5, 6, 7, 0], [8, 0, 0, 0]]
    assert batch["padding_mask"].tolist() == [[True, True, True, False], [True, False, False, False]]
    assert batch["labels"].tolist() == [1, 3]


def test_pooling_picks_the_right_token():
    hidden = torch.arange(12.0).view(2, 6, 1)
    mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    for pooling, expected in [("cls", [0.0, 6.0]), ("last", [2.0, 11.0])]:
        head = ClassificationHead(1, 1, pooling).eval()
        torch.nn.init.ones_(head.linear.weight)
        assert head(hidden, mask).flatten().tolist() == expected


@ARCH
def test_padding_does_not_change_predictions(cfg, arch):
    model = make_classifier(cfg, arch).eval()
    ids = torch.randint(1, 100, (2, 10))
    short = model(ids, torch.ones(2, 10, dtype=torch.bool))
    padded = torch.cat([ids, torch.zeros(2, 6, dtype=torch.long)], dim=1)
    torch.testing.assert_close(model(padded, torch.arange(16).expand(2, 16) < 10), short, atol=1e-5, rtol=0)


@ARCH
def test_classifier_overfits_one_batch(cfg, arch):
    model, batch = make_classifier(replace(cfg, dropout=0.0), arch), make_batch()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(100):
        optimizer.zero_grad()
        loss = classification_loss(model, batch)
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05
    assert evaluate_classifier(model.eval(), [batch], torch.device("cpu"), 4)["val_acc"] == 1.0


def test_frozen_backbone_gets_no_gradients_or_dropout(cfg):
    model = make_classifier(cfg, "bert", freeze=True).train()
    classification_loss(model, make_batch()).backward()
    assert all(p.grad is None for p in model.backbone.parameters())
    assert model.head.linear.weight.grad is not None
    assert not model.backbone.training and model.head.training


def test_scores_on_a_hand_computed_matrix():
    scores = classification_scores(np.array([[8, 2], [4, 6]]))
    assert scores["acc"] == pytest.approx(0.7)
    assert scores["macro_f1"] == pytest.approx((16 / 22 + 12 / 18) / 2)


def test_gpt_hub_round_trip(cfg, tmp_path):
    model = GPTModel(cfg).eval()
    gpt_for_hub(model).save_pretrained(tmp_path)
    loaded = GPTForHub.from_pretrained(tmp_path).eval()
    ids = torch.randint(0, 100, (2, 16))
    assert torch.equal(loaded(ids), model(ids))
    assert loaded.lm_head.weight is loaded.embeddings.token.weight
    assert (tmp_path / "model.safetensors").exists()


@ARCH
def test_classifier_hub_round_trip(cfg, tmp_path, arch):
    model, batch = make_classifier(cfg, arch).eval(), make_batch()
    classifier_for_hub(model, arch, ["a", "b", "c", "d"]).save_pretrained(tmp_path)
    loaded = ClassifierForHub.from_pretrained(tmp_path).eval()
    args = batch["input_ids"], batch["padding_mask"]
    assert torch.equal(loaded(*args), model(*args))
    assert loaded.labels == ["a", "b", "c", "d"]
