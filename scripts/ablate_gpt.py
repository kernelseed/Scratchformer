"""GPT ablations on WikiText-103: context length, learning rate and model size.

Each run changes one factor of configs/gpt_50m.yaml and sees the same number of training
tokens. The baseline is repeated with a second seed to show how much results vary by chance.
Finished runs are skipped and an interrupted one resumes, so the command can be re-run.

Example: python -m scripts.ablate_gpt --steps 500
"""

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from src.model.config import ModelConfig
from src.model.gpt import GPTModel
from src.train.metrics import perplexity
from src.utils.logging import count_parameters

BASE_CONFIG = Path("configs/gpt_50m.yaml")
# name -> (factor, value shown in the table, overrides)
VARIANTS: dict[str, tuple[str, str, dict]] = {
    "base": ("baseline", "51M, context 256, LR 5e-4", {}),
    "base_seed43": ("baseline, second seed", "same", {"train": {"seed": 43}}),
    "lr_2e-4": ("learning rate", "2e-4", {"train": {"lr": 0.0002}}),
    "lr_1.25e-3": ("learning rate", "1.25e-3", {"train": {"lr": 0.00125}}),
    # Batch size changes with context so that tokens per step stay equal.
    "ctx_128": ("context length", "128", {"model": {"max_seq_len": 128}, "train": {"batch_size": 32}}),
    "ctx_512": ("context length", "512", {"model": {"max_seq_len": 512}, "train": {"batch_size": 8}}),
    "size_16m": (
        "model size",
        "4 layers, width 256",
        {"model": {"n_layers": 4, "d_model": 256, "n_heads": 4, "d_ff": 1024}},
    ),
    "size_30m": (
        "model size",
        "6 layers, width 384",
        {"model": {"n_layers": 6, "d_model": 384, "n_heads": 6, "d_ff": 1536}},
    ),
}


def variant_config(name: str, steps: int) -> dict:
    """The base config with one variant's overrides and the ablation budget applied."""
    raw = yaml.safe_load(BASE_CONFIG.read_text())
    raw["train"] |= {"max_steps": steps, "eval_every": max(1, steps // 2)}
    for section, values in VARIANTS[name][2].items():
        raw[section] |= values
    return raw


def final_metrics(run_dir: Path) -> dict[str, float]:
    """Last logged value of every metric, plus the last step."""
    with (run_dir / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    return {r["name"]: float(r["value"]) for r in rows} | {"step": int(rows[-1]["step"])}


def run_variant(name: str, steps: int, out: Path) -> dict:
    """Train one variant unless it already finished, and return its table row."""
    run_name = f"ablation_{steps}/{name}"
    run_dir, ckpt_dir = Path("runs") / run_name, Path("checkpoints") / run_name
    raw = variant_config(name, steps)
    done = run_dir / "done"
    if not done.exists():
        config = out / f"{name}.yaml"
        config.write_text(yaml.safe_dump(raw, sort_keys=False))
        mode = "--resume" if (ckpt_dir / "last.pt").exists() else "--overwrite"
        cmd = [sys.executable, "-m", "scripts.pretrain_gpt", "--config", str(config)]
        print(f"\n=== {name} ===", flush=True)
        subprocess.run([*cmd, "--run-name", run_name, mode], check=True)
        done.touch()
        shutil.rmtree(ckpt_dir)  # only the metrics are needed
    metrics = final_metrics(run_dir)
    factor, value, _ = VARIANTS[name]
    return {
        "factor": factor,
        "value": value,
        "params_m": round(count_parameters(GPTModel(ModelConfig(**raw["model"]))) / 1e6, 1),
        "val_loss": round(metrics["val_loss"], 3),
        "val_ppl": round(perplexity(metrics["val_loss"]), 1),
        "sec_per_step": round(metrics["sec_per_step"], 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--only", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    args = p.parse_args()

    config_dir = Path("runs") / f"ablation_{args.steps}" / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    rows = [run_variant(name, args.steps, config_dir) for name in args.only]

    results = Path("results")
    results.mkdir(exist_ok=True)
    stem = f"gpt_ablations_{args.steps}"
    with (results / f"{stem}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    lines += ["| " + " | ".join(str(v) for v in row.values()) + " |" for row in rows]
    (results / f"{stem}.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
