"""Generic training loop, shared by pretraining and fine-tuning."""

import contextlib
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from src.utils.logging import RunLogger

LossFn = Callable[[nn.Module, dict[str, Tensor]], Tensor]
EvalFn = Callable[[nn.Module], dict[str, float]]


@dataclass
class TrainConfig:
    """Optimisation settings. One step is one optimizer update of `grad_accum` batches."""

    max_steps: int = 1000
    batch_size: int = 16
    grad_accum: int = 1
    lr: float = 5e-4
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_every: int = 500
    log_every: int = 20
    patience: int | None = None  # evals without improvement before stopping
    monitor: str = "val_loss"
    higher_is_better: bool = False
    seed: int = 42
    amp: str = "auto"  # auto, off, fp16 or bf16


def resolve_amp_dtype(device: torch.device, amp: str) -> torch.dtype | None:
    """Pick the autocast dtype, or None for full precision.

    "auto" uses bf16 on CUDA where supported and fp16 elsewhere on GPU (on an M1 Pro, fp16 was
    about 16% faster than fp32, and bf16 slightly slower). CPU always runs in full precision.
    """
    if amp not in ("auto", "off", "fp16", "bf16"):
        raise ValueError(f"unknown amp mode: {amp}")
    if device.type == "cpu" or amp == "off":
        return None
    if amp == "auto":
        amp = "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp16"
    return torch.bfloat16 if amp == "bf16" else torch.float16


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warmup, then cosine decay from `lr` to `lr * min_lr_ratio`. `step` is 0-based."""
    warmup = max(1, int(cfg.warmup_ratio * cfg.max_steps))
    if step < warmup:
        return cfg.lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, cfg.max_steps - warmup))
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * cosine)


def build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.AdamW:
    """AdamW with weight decay on matrices only, not on biases or LayerNorm weights."""
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in params if p.ndim >= 2], "weight_decay": cfg.weight_decay},
        {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr)


class Trainer:
    """AdamW training with warmup + cosine LR, clipping, accumulation, AMP and checkpoints.

    `train_loader` must use a `ResumableBatchSampler`. Writes `best.pt` (weights only) and
    `last.pt` (full state, for resuming) to `ckpt_dir`. `metadata` is stored in both.
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: TrainConfig,
        train_loader: DataLoader,
        loss_fn: LossFn,
        eval_fn: EvalFn,
        device: torch.device,
        ckpt_dir: Path,
        logger: RunLogger,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.model = model.to(device)
        self.cfg = cfg
        self.train_loader = train_loader
        self.loss_fn = loss_fn
        self.eval_fn = eval_fn
        self.device = device
        self.ckpt_dir = ckpt_dir
        self.logger = logger
        self.metadata = metadata or {}
        self.optimizer = build_optimizer(model, cfg)
        self.step = 0
        self.best = -math.inf if cfg.higher_is_better else math.inf
        self.bad_evals = 0

        # fp16 gradients can underflow to zero, so scale the loss up. bf16 does not need this.
        self.amp_dtype = resolve_amp_dtype(device, cfg.amp)
        use_scaler = self.amp_dtype == torch.float16
        self.scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)

    def _autocast(self) -> contextlib.AbstractContextManager:
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=self.amp_dtype)

    def train(self) -> dict[str, float]:
        """Train to `max_steps` or early stopping. Returns the last evaluation metrics."""
        cfg = self.cfg
        self.train_loader.batch_sampler.start_batch = self.step * cfg.grad_accum
        # Creating a DataLoader iterator draws from the global RNG. Undo that, or a resumed run
        # would see different dropout masks from an uninterrupted one.
        rng = torch.get_rng_state()
        batches = iter(self.train_loader)
        torch.set_rng_state(rng)
        metrics = self.evaluate() if self.step == 0 else {}
        self.model.train()
        window_start, window_steps = time.perf_counter(), 0

        while self.step < cfg.max_steps:
            lr = lr_at(self.step, cfg)
            loss, grad_norm = self._update(batches, lr)
            self.step += 1
            window_steps += 1

            if self.step % cfg.log_every == 0 or self.step == cfg.max_steps:
                loss_value = loss.item()  # waits for the device, so the timing below is real
                if not math.isfinite(loss_value):
                    raise RuntimeError(f"loss is {loss_value} at step {self.step}")
                sec = (time.perf_counter() - window_start) / window_steps
                self.logger.log(
                    self.step,
                    {"train_loss": loss_value, "lr": lr, "grad_norm": grad_norm.item(), "sec_per_step": sec},
                )
                window_start, window_steps = time.perf_counter(), 0

            if self.step % cfg.eval_every == 0 or self.step == cfg.max_steps:
                eval_start = time.perf_counter()
                metrics = self.evaluate()
                self.save("last.pt", full=True)
                window_start += time.perf_counter() - eval_start
                if cfg.patience is not None and self.bad_evals >= cfg.patience:
                    print(f"early stop: no better {cfg.monitor} in {self.bad_evals} evals")
                    break
        return metrics

    def _update(self, batches, lr: float) -> tuple[Tensor, Tensor]:
        """One optimizer update. Returns the mean loss and the gradient norm before clipping."""
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        total = torch.zeros((), device=self.device)
        for _ in range(self.cfg.grad_accum):
            batch = {k: v.to(self.device) for k, v in next(batches).items()}
            with self._autocast():
                loss = self.loss_fn(self.model, batch) / self.cfg.grad_accum
            self.scaler.scale(loss).backward()
            total += loss.detach()
        self.scaler.unscale_(self.optimizer)
        grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        return total, grad_norm

    def evaluate(self) -> dict[str, float]:
        """Run `eval_fn`, log it, and save `best.pt` if the monitored metric improved."""
        was_training = self.model.training
        self.model.eval()
        with self._autocast():
            metrics = self.eval_fn(self.model)
        self.model.train(was_training)
        self.logger.log(self.step, metrics)

        value = metrics[self.cfg.monitor]
        if value > self.best if self.cfg.higher_is_better else value < self.best:
            self.best, self.bad_evals = value, 0
            self.save("best.pt", full=False)
        else:
            self.bad_evals += 1
        return metrics

    def save(self, name: str, full: bool) -> None:
        """Write a checkpoint. `full` adds what `resume` needs."""
        state = {"model": self.model.state_dict(), "step": self.step, "metadata": self.metadata}
        if full:
            state |= {
                "optimizer": self.optimizer.state_dict(),
                "scaler": self.scaler.state_dict(),
                "best": self.best,
                "bad_evals": self.bad_evals,
                "cpu_rng": torch.get_rng_state(),
                "device_rng": self._device_rng(),
            }
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.ckpt_dir / f"{name}.tmp"
        torch.save(state, tmp)
        tmp.replace(self.ckpt_dir / name)  # atomic, so a crash never leaves half a file

    def resume(self) -> None:
        """Restore weights, optimizer, counters and RNG from `last.pt`."""
        state = torch.load(self.ckpt_dir / "last.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        self.step, self.best = state["step"], state["best"]
        self.bad_evals = state["bad_evals"]
        torch.set_rng_state(state["cpu_rng"])
        if state["device_rng"] is not None and self.device.type != "cpu":
            getattr(torch, self.device.type).set_rng_state(state["device_rng"])

    def _device_rng(self) -> Tensor | None:
        if self.device.type == "cpu":
            return None
        return getattr(torch, self.device.type).get_rng_state()
