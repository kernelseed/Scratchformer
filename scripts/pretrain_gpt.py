"""Pretrain GPT on WikiText. Example: python -m scripts.pretrain_gpt --small --steps 200"""

from dataclasses import asdict
from functools import partial

from tokenizers import Tokenizer
from torch.utils.data import DataLoader

from src.data.lm_data import PackedLMDataset, ResumableBatchSampler, load_wikitext, tokenize_lines
from src.model.gpt import GPTModel
from src.train.metrics import evaluate_lm, lm_loss, perplexity, unigram_loss
from src.train.run import pretrain_parser, setup_run
from src.train.trainer import Trainer
from src.utils.logging import RunLogger, count_parameters
from src.utils.seed import get_device, set_seed


def main() -> None:
    args = pretrain_parser(__doc__, "configs/gpt_small.yaml").parse_args()
    run = setup_run(args, prefix="gpt")
    cfg, train_cfg = run.model_cfg, run.train_cfg
    set_seed(train_cfg.seed)
    device = get_device()

    tokenizer = Tokenizer.from_pretrained("gpt2")
    train_tokens = tokenize_lines(load_wikitext(run.dataset, "train"), tokenizer)
    val_tokens = tokenize_lines(load_wikitext(run.dataset, "validation"), tokenizer)
    train_set = PackedLMDataset(train_tokens, cfg.max_seq_len)
    val_set = PackedLMDataset(val_tokens, cfg.max_seq_len)
    sampler = ResumableBatchSampler(len(train_set), train_cfg.batch_size, train_cfg.seed)

    model = GPTModel(cfg)
    baseline = unigram_loss(train_tokens, val_tokens[1:], cfg.vocab_size)
    print(f"device {device} | {count_parameters(model) / 1e6:.1f}M parameters")
    print(f"{run.dataset}: {len(train_tokens):,} train / {len(val_tokens):,} val tokens")
    print(f"unigram baseline: val loss {baseline:.3f}, perplexity {perplexity(baseline):.1f}")

    val_loader = DataLoader(val_set, batch_size=train_cfg.batch_size)
    trainer = Trainer(
        model=model,
        cfg=train_cfg,
        train_loader=DataLoader(train_set, batch_sampler=sampler),
        loss_fn=lm_loss,
        eval_fn=partial(evaluate_lm, loader=val_loader, device=device),
        device=device,
        ckpt_dir=run.ckpt_dir,
        logger=RunLogger(run.run_dir / "metrics.csv"),
        metadata={"model_config": asdict(cfg), "tokenizer": "gpt2", "dataset": run.dataset},
    )
    if args.resume:
        trainer.resume()
        print(f"resumed at step {trainer.step}")
    trainer.train()
    print(f"best val loss {trainer.best:.3f}, perplexity {perplexity(trainer.best):.1f}", end=" ")
    print(f"(unigram {perplexity(baseline):.1f}) | saved to {run.ckpt_dir}/best.pt")


if __name__ == "__main__":
    main()
