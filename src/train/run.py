"""Run setup shared by the pretraining scripts: CLI flags, config, output folders."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from src.model.config import ModelConfig
from src.train.trainer import TrainConfig


def pretrain_parser(description: str, default_config: str) -> argparse.ArgumentParser:
    """Command-line flags common to GPT and BERT pretraining."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", type=Path, default=Path(default_config))
    p.add_argument("--small", action="store_true", help="use WikiText-2 instead of WikiText-103")
    p.add_argument("--steps", type=int, help="override train.max_steps")
    p.add_argument("--eval-every", type=int, help="override train.eval_every")
    p.add_argument("--sdpa", action="store_true", help="use PyTorch's fused attention")
    p.add_argument("--run-name", help="default: <model>_<dataset>")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="continue from last.pt")
    mode.add_argument("--overwrite", action="store_true", help="replace an existing run")
    return p


@dataclass
class Run:
    """Resolved settings and output locations of one training run."""

    model_cfg: ModelConfig
    train_cfg: TrainConfig
    dataset: str
    run_dir: Path
    ckpt_dir: Path


def setup_run(args: argparse.Namespace, prefix: str) -> Run:
    """Load the config, apply overrides, guard existing checkpoints and save the final config."""
    raw = yaml.safe_load(args.config.read_text())
    if args.steps is not None:
        raw["train"]["max_steps"] = args.steps
    if args.eval_every is not None:
        raw["train"]["eval_every"] = args.eval_every
    if args.sdpa:
        raw["model"]["use_sdpa"] = True

    dataset = "wikitext-2" if args.small else "wikitext-103"
    name = args.run_name or f"{prefix}_{dataset}"
    run = Run(
        model_cfg=ModelConfig(**raw["model"]),
        train_cfg=TrainConfig(**raw["train"]),
        dataset=dataset,
        run_dir=Path("runs") / name,
        ckpt_dir=Path("checkpoints") / name,
    )
    if args.resume and not (run.ckpt_dir / "last.pt").exists():
        raise SystemExit(f"nothing to resume: {run.ckpt_dir}/last.pt does not exist")
    if run.ckpt_dir.exists() and not (args.resume or args.overwrite):
        raise SystemExit(f"{run.ckpt_dir} exists. Pass --resume, --overwrite or a new --run-name.")
    if args.overwrite:
        (run.run_dir / "metrics.csv").unlink(missing_ok=True)

    run.run_dir.mkdir(parents=True, exist_ok=True)
    saved = {"dataset": dataset, "model": asdict(run.model_cfg), "train": asdict(run.train_cfg)}
    (run.run_dir / "config.yaml").write_text(yaml.safe_dump(saved, sort_keys=False))
    return run
