"""Gradio demo: text generation and news classification with the from-scratch models."""

from pathlib import Path

import gradio as gr
import torch
from tokenizers import Tokenizer

from src.hub import ClassifierForHub, GPTForHub

MODELS = Path(__file__).parent / "models"
gpt = GPTForHub.from_pretrained(MODELS / "gpt").eval()
gpt_tokenizer = Tokenizer.from_file(str(MODELS / "gpt" / "tokenizer.json"))
classifier = ClassifierForHub.from_pretrained(MODELS / "classifier").eval()
cls_tokenizer = Tokenizer.from_file(str(MODELS / "classifier" / "tokenizer.json"))
MAX_LEN = 128


def generate(prompt: str, max_new_tokens: int, temperature: float, top_k: int, top_p: float) -> str:
    ids = gpt_tokenizer.encode(prompt).ids
    if not ids:
        raise gr.Error("Type a prompt first.")
    out = gpt.generate(torch.tensor([ids]), int(max_new_tokens), temperature, int(top_k), top_p)
    return gpt_tokenizer.decode(out[0].tolist())


@torch.no_grad()
def classify(text: str) -> dict[str, float]:
    ids = cls_tokenizer.encode(text, add_special_tokens=False).ids
    if not ids:
        raise gr.Error("Type some text first.")
    if classifier.arch == "bert":
        cls_id, sep_id = cls_tokenizer.token_to_id("[CLS]"), cls_tokenizer.token_to_id("[SEP]")
        ids = [cls_id, *ids[: MAX_LEN - 2], sep_id]
    batch = torch.tensor([ids[:MAX_LEN]])
    probs = classifier(batch, torch.ones_like(batch, dtype=torch.bool))[0].softmax(-1)
    return dict(zip(classifier.labels, probs.tolist()))


with gr.Blocks(title="Scratchformer") as demo:
    gr.Markdown(
        "# Scratchformer\nTwo small models written and trained from zero as a learning "
        "project. Generated text is often wrong or incoherent."
    )
    with gr.Tab("Write text"):
        gr.Interface(
            generate,
            [
                gr.Textbox("The history of the city", label="Prompt"),
                gr.Slider(10, 200, 80, step=10, label="Tokens to add"),
                gr.Slider(0, 1.5, 0.8, step=0.1, label="Temperature (0 = always the likeliest token)"),
                gr.Slider(1, 200, 50, step=1, label="Top-k"),
                gr.Slider(0.1, 1.0, 0.95, step=0.05, label="Top-p"),
            ],
            gr.Textbox(label="Output", lines=8),
            flagging_mode="never",
        )
    with gr.Tab("Classify news"):
        gr.Interface(
            classify,
            gr.Textbox(label="News text", lines=4),
            gr.Label(label="Topic"),
            examples=[
                "Stocks fell sharply on Monday as oil prices rose.",
                "The striker scored twice in the final minutes to win the cup.",
            ],
            cache_examples=False,
            flagging_mode="never",
        )

if __name__ == "__main__":
    demo.launch()
