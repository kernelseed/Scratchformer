"""Pretrain BERT with masked-LM on WikiText plus unlabeled AG News training text.

Example: python -m scripts.pretrain_bert --small --steps 200
"""

from dataclasses import asdict
from functools import partial

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

from src.data.cls_data import load_agnews
from src.data.lm_data import PackedMLMDataset, ResumableBatchSampler, load_wikitext, tokenize_lines
from src.data.mlm_collator import MLMCollator
from src.model.bert import BERTModel
from src.train.metrics import IGNORE_INDEX, evaluate_mlm, mlm_loss, unigram_loss
from src.train.run import pretrain_parser, setup_run
from src.train.trainer import Trainer
from src.utils.logging import RunLogger, count_parameters
from src.utils.seed import get_device, set_seed

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


def main() -> None:
    args = pretrain_parser(__doc__, "configs/bert_small.yaml").parse_args()
    run = setup_run(args, prefix="bert")
    cfg, train_cfg = run.model_cfg, run.train_cfg
    set_seed(train_cfg.seed)
    device = get_device()

    tokenizer = Tokenizer.from_pretrained("bert-base-uncased")
    special = {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS}
    cls_id, sep_id = special["[CLS]"], special["[SEP]"]
    news = load_agnews()  # labels are not used; the test split is never touched

    def build(wiki_split: str, news_split: str) -> tuple[np.ndarray, PackedMLMDataset]:
        wiki = tokenize_lines(load_wikitext(run.dataset, wiki_split), tokenizer)
        articles = tokenize_lines(news[news_split].texts, tokenizer, end_id=sep_id)
        print(f"{news_split}: {len(wiki):,} {run.dataset} + {len(articles):,} AG News tokens")
        tokens = np.concatenate([wiki, articles])
        return tokens, PackedMLMDataset(tokens, cfg.max_seq_len, cls_id, sep_id)

    train_tokens, train_set = build("train", "train")
    _, val_set = build("validation", "val")
    sampler = ResumableBatchSampler(len(train_set), train_cfg.batch_size, train_cfg.seed)
    make_collator = partial(MLMCollator, cfg.vocab_size, special["[MASK]"], list(special.values()))

    # Mask the validation set once, so every evaluation scores the same positions.
    fixed_masks = make_collator(generator=torch.Generator().manual_seed(train_cfg.seed))
    val_batches = list(DataLoader(val_set, batch_size=train_cfg.batch_size, collate_fn=fixed_masks))

    # Context-free baselines. Special tokens are never targets, so leave them out.
    targets = torch.cat([b["labels"][b["labels"] != IGNORE_INDEX] for b in val_batches]).numpy()
    regular = train_tokens[~np.isin(train_tokens, list(special.values()))]
    base_loss = unigram_loss(regular, targets, cfg.vocab_size)
    base_acc = float((targets == np.bincount(regular).argmax()).mean())

    model = BERTModel(cfg)
    print(f"device {device} | {count_parameters(model) / 1e6:.1f}M parameters")
    print(f"baseline: unigram loss {base_loss:.3f}, most-common-token accuracy {base_acc:.1%}")

    trainer = Trainer(
        model=model,
        cfg=train_cfg,
        train_loader=DataLoader(train_set, batch_sampler=sampler, collate_fn=make_collator()),
        loss_fn=mlm_loss,
        eval_fn=partial(evaluate_mlm, loader=val_batches, device=device),
        device=device,
        ckpt_dir=run.ckpt_dir,
        logger=RunLogger(run.run_dir / "metrics.csv"),
        metadata={
            "model_config": asdict(cfg),
            "tokenizer": "bert-base-uncased",
            "dataset": f"{run.dataset}+ag_news",
        },
    )
    if args.resume:
        trainer.resume()
        print(f"resumed at step {trainer.step}")
    metrics = trainer.train()
    if metrics:
        print(f"final masked-token accuracy {metrics['val_mlm_acc']:.1%} (baseline {base_acc:.1%})")
    print(f"best val loss {trainer.best:.3f} (unigram {base_loss:.3f}) | saved to {run.ckpt_dir}/best.pt")


if __name__ == "__main__":
    main()
