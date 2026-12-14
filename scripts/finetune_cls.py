"""Fine-tune on AG News and update the comparison table in results/.

Example: python -m scripts.finetune_cls --backbone bert_scratch
"""

import argparse
import csv
import json
import shutil
import time
from functools import partial
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from src.data.cls_data import AGNEWS_LABELS, ClassificationDataset, TextSplit, load_agnews, pad_collate
from src.data.lm_data import ResumableBatchSampler
from src.train.backbones import BACKBONES, build_classifier, token_setup
from src.train.metrics import (
    classification_loss,
    classification_scores,
    confusion_matrix,
    evaluate_classifier,
)
from src.train.trainer import TrainConfig, Trainer
from src.utils.logging import RunLogger, count_parameters
from src.utils.seed import get_device, set_seed

RESULTS = Path("results/agnews")
N_CLASSES = len(AGNEWS_LABELS)


def train_once(args, cfg: dict, data: dict, pad_id: int, device, lr: float, epochs: float, name: str) -> Trainer:
    """One fine-tuning run. The best checkpoint by validation accuracy is reloaded at the end."""
    set_seed(cfg["train"]["seed"])
    batch_size = cfg["train"]["batch_size"]
    sampler = ResumableBatchSampler(len(data["train"]), batch_size, cfg["train"]["seed"])
    steps = max(1, int(epochs * sampler.batches_per_epoch))
    train_cfg = TrainConfig(**cfg["train"], lr=lr, max_steps=steps, eval_every=max(1, steps // 6))

    collate = partial(pad_collate, pad_id=pad_id)
    val_loader = DataLoader(data["val"], batch_size=128, collate_fn=collate)
    ckpt_dir, run_dir = Path("checkpoints") / name, Path("runs") / name
    (run_dir / "metrics.csv").unlink(missing_ok=True)
    model = build_classifier(
        args.backbone, N_CLASSES, cfg["dropout"], args.bert_ckpt, args.gpt_ckpt, args.freeze
    )
    print(f"\n=== {name}: lr {lr}, {steps} steps, {count_parameters(model) / 1e6:.1f}M trainable ===")
    trainer = Trainer(
        model=model,
        cfg=train_cfg,
        train_loader=DataLoader(data["train"], batch_sampler=sampler, collate_fn=collate),
        loss_fn=classification_loss,
        eval_fn=partial(evaluate_classifier, loader=val_loader, device=device, n_classes=N_CLASSES),
        device=device,
        ckpt_dir=ckpt_dir,
        logger=RunLogger(run_dir / "metrics.csv"),
        metadata={"backbone": args.backbone, "lr": lr, "labels": AGNEWS_LABELS},
    )
    trainer.train()
    best = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=True)
    trainer.model.load_state_dict(best["model"])
    (ckpt_dir / "last.pt").unlink()  # optimizer state is not needed once a run has finished
    return trainer


def write_tables() -> None:
    """Rebuild the comparison table from every saved result."""
    rows, confusions = [], []
    for path in sorted(RESULTS.glob("*.json"), key=lambda p: -json.loads(p.read_text())["test_acc"]):
        result = json.loads(path.read_text())
        confusions.append((result["model"], result.pop("confusion")))
        result.pop("sweep")
        rows.append(result)
    with (RESULTS / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    lines += ["| " + " | ".join(str(v) for v in row.values()) + " |" for row in rows]
    for name, confusion in confusions:
        lines += ["", f"**{name}** confusion matrix (rows = true, columns = predicted)", ""]
        lines += ["| | " + " | ".join(AGNEWS_LABELS) + " |", "|" + "---|" * (N_CLASSES + 1)]
        lines += [f"| {a} | " + " | ".join(map(str, r)) + " |" for a, r in zip(AGNEWS_LABELS, confusion)]
    (RESULTS / "comparison.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--backbone", choices=BACKBONES, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/finetune_agnews.yaml"))
    p.add_argument("--bert-ckpt", type=Path, default=Path("checkpoints/bert_50m/best.pt"))
    p.add_argument("--gpt-ckpt", type=Path, default=Path("checkpoints/gpt_50m/best.pt"))
    p.add_argument("--freeze", action="store_true", help="train only the head (linear probe)")
    p.add_argument("--limit", type=int, help="smoke test: use this many examples per split")
    p.add_argument("--device", help="default: best available")
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    device = torch.device(args.device) if args.device else get_device()
    setup = token_setup(args.backbone)
    splits = load_agnews()
    if args.limit:
        splits = {k: TextSplit(s.texts[: args.limit], s.labels[: args.limit]) for k, s in splits.items()}
    data = {
        name: ClassificationDataset(split, setup.tokenizer, cfg["max_len"], setup.cls_id, setup.sep_id)
        for name, split in splits.items()
    }
    name = args.backbone + ("_frozen" if args.freeze else "") + ("_smoke" if args.limit else "")
    run = partial(train_once, args, cfg, data, setup.pad_id, device)

    sweep = {}
    for lr in cfg["lrs"]:
        sweep_name = f"cls_{name}/sweep_{lr}"
        sweep[lr] = run(lr=lr, epochs=cfg["sweep_epochs"], name=sweep_name).best
        shutil.rmtree(Path("checkpoints") / sweep_name)
    best_lr = max(sweep, key=sweep.get)
    print("validation accuracy by learning rate:", sweep)

    start = time.perf_counter()
    trainer = run(lr=best_lr, epochs=cfg["epochs"], name=f"cls_{name}/final")
    minutes = (time.perf_counter() - start) / 60

    test_loader = DataLoader(
        data["test"], batch_size=128, collate_fn=partial(pad_collate, pad_id=setup.pad_id)
    )
    confusion = confusion_matrix(trainer.model.eval(), test_loader, device, N_CLASSES)
    scores = classification_scores(confusion)
    result = {
        "model": name,
        "test_acc": round(scores["acc"], 4),
        "test_macro_f1": round(scores["macro_f1"], 4),
        "val_acc": round(trainer.best, 4),
        "lr": best_lr,
        "epochs": cfg["epochs"],
        "params_m": round(sum(p.numel() for p in trainer.model.parameters()) / 1e6, 1),
        "train_minutes": round(minutes, 1),
        "sweep": {str(lr): round(acc, 4) for lr, acc in sweep.items()},
        "confusion": confusion.tolist(),
    }
    print(json.dumps(result))
    if not args.limit:
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
        write_tables()


if __name__ == "__main__":
    main()
