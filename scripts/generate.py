"""Sample text from a GPT checkpoint.

Example: python -m scripts.generate --ckpt checkpoints/gpt_wikitext-2/best.pt --prompt "The film"
"""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from src.model.config import ModelConfig
from src.model.gpt import GPTModel
from src.utils.seed import get_device, set_seed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--prompt", default="The history of the city")
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--num-samples", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    device = get_device()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model = GPTModel(ModelConfig(**ckpt["metadata"]["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device)

    tokenizer = Tokenizer.from_pretrained(ckpt["metadata"]["tokenizer"])
    ids = torch.tensor([tokenizer.encode(args.prompt).ids] * args.num_samples, device=device)
    out = model.generate(ids, args.max_new_tokens, args.temperature, args.top_k, args.top_p)
    for i, row in enumerate(out.tolist(), start=1):
        print(f"--- sample {i} ---\n{tokenizer.decode(row)}\n")


if __name__ == "__main__":
    main()
