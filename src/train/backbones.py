"""Builds the classifiers compared in Phase 3."""

from dataclasses import dataclass, replace
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch import Tensor, nn

from src.model.bert import BERTModel
from src.model.config import ModelConfig
from src.model.gpt import GPTModel
from src.model.heads import ClassificationHead, SequenceClassifier

BACKBONES = ("bert_scratch", "bert_random", "gpt_scratch", "hf_bert")
HF_BERT = "google-bert/bert-base-uncased"


class HFBertBackbone(nn.Module):
    """Pretrained Hugging Face BERT behind our `encode` interface. Used only as a reference."""

    def __init__(self, dropout: float) -> None:
        super().__init__()
        from transformers import AutoModel

        self.bert = AutoModel.from_pretrained(
            HF_BERT,
            add_pooling_layer=False,
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
        )
        self.d_model = self.bert.config.hidden_size

    def encode(self, ids: Tensor, padding_mask: Tensor) -> Tensor:
        return self.bert(input_ids=ids, attention_mask=padding_mask.long()).last_hidden_state


@dataclass
class TokenSetup:
    """The tokenizer a backbone needs, and its special ids."""

    tokenizer: Tokenizer
    pad_id: int
    cls_id: int | None = None
    sep_id: int | None = None


def token_setup(backbone: str) -> TokenSetup:
    if backbone == "gpt_scratch":
        tokenizer = Tokenizer.from_pretrained("gpt2")
        return TokenSetup(tokenizer, pad_id=tokenizer.token_to_id("<|endoftext|>"))
    tokenizer = Tokenizer.from_pretrained("bert-base-uncased")
    pad, cls, sep = (tokenizer.token_to_id(t) for t in ("[PAD]", "[CLS]", "[SEP]"))
    return TokenSetup(tokenizer, pad, cls, sep)


def load_pretrained(ckpt: Path, cls: type[nn.Module], dropout: float, load_weights: bool = True) -> nn.Module:
    """Build a from-scratch model from a pretraining checkpoint, optionally without its weights."""
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model = cls(replace(ModelConfig(**state["metadata"]["model_config"]), dropout=dropout))
    if load_weights:
        model.load_state_dict(state["model"])
    return model


def build_classifier(
    backbone: str, n_classes: int, dropout: float, bert_ckpt: Path, gpt_ckpt: Path, freeze: bool = False
) -> SequenceClassifier:
    """`bert_random` has the architecture of `bert_ckpt` but fresh weights."""
    if backbone == "hf_bert":
        model = HFBertBackbone(dropout)
        d_model = model.d_model
    else:
        if backbone == "gpt_scratch":
            model = load_pretrained(gpt_ckpt, GPTModel, dropout)
        else:
            model = load_pretrained(bert_ckpt, BERTModel, dropout, load_weights=backbone == "bert_scratch")
        d_model = model.cfg.d_model
    pooling = "last" if backbone == "gpt_scratch" else "cls"
    return SequenceClassifier(model, ClassificationHead(d_model, n_classes, pooling, dropout), freeze)
