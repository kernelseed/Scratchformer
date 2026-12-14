"""Hugging Face Hub versions of the models: adds save_pretrained / from_pretrained."""

from dataclasses import asdict

from huggingface_hub import PyTorchModelHubMixin

from src.model.bert import BERTModel
from src.model.config import ModelConfig
from src.model.gpt import GPTModel
from src.model.heads import ClassificationHead, SequenceClassifier


class GPTForHub(GPTModel, PyTorchModelHubMixin):
    """`GPTModel` built from plain keyword arguments, so they can be stored in config.json."""

    def __init__(self, **model_config) -> None:
        super().__init__(ModelConfig(**model_config))


class ClassifierForHub(SequenceClassifier, PyTorchModelHubMixin):
    """A from-scratch backbone with its classification head. `arch` is "bert" or "gpt"."""

    def __init__(self, arch: str, labels: list[str], **model_config) -> None:
        cfg = ModelConfig(**model_config)
        backbone = {"bert": BERTModel, "gpt": GPTModel}[arch](cfg)
        pooling = {"bert": "cls", "gpt": "last"}[arch]
        super().__init__(backbone, ClassificationHead(cfg.d_model, len(labels), pooling, cfg.dropout))
        self.arch = arch
        self.labels = labels


def gpt_for_hub(model: GPTModel) -> GPTForHub:
    """Copy a trained GPT into its Hub version."""
    hub_model = GPTForHub(**asdict(model.cfg))
    hub_model.load_state_dict(model.state_dict())
    return hub_model.eval()


def classifier_for_hub(model: SequenceClassifier, arch: str, labels: list[str]) -> ClassifierForHub:
    """Copy a trained classifier into its Hub version."""
    hub_model = ClassifierForHub(arch=arch, labels=labels, **asdict(model.backbone.cfg))
    hub_model.load_state_dict(model.state_dict())
    return hub_model.eval()
