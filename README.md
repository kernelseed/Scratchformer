# Transformer from scratch

A modular Transformer library in PyTorch that supports a GPT-style decoder and a BERT-style
encoder from the same attention and block code. The full spec is in
[docs/BUILD_PROMPT.md](docs/BUILD_PROMPT.md).

**Status:** both models and both pretraining scripts work and pass smoke tests. Full pretraining
runs, classification fine-tuning and the final comparison come next.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Tests

```bash
source .venv/bin/activate
pytest
```

## Train and sample GPT

The data (WikiText) and the GPT-2 tokenizer download from Hugging Face on first use.

```bash
# Smoke test: 200 steps on WikiText-2
python -m scripts.pretrain_gpt --small --steps 200 --eval-every 100 --run-name gpt_smoke

# Sample from the best checkpoint
python -m scripts.generate --ckpt checkpoints/gpt_smoke/best.pt --prompt "The history of the city"
```

| `pretrain_gpt` / `pretrain_bert` flag | Meaning |
|---|---|
| `--small` | WikiText-2 instead of WikiText-103 |
| `--steps N`, `--eval-every N` | override the config |
| `--run-name NAME` | output folder name under `runs/` and `checkpoints/` |
| `--resume` / `--overwrite` | continue or replace an existing run (otherwise refused) |
| `--config PATH`, `--sdpa` | other settings; PyTorch's fused attention |

`generate` takes `--temperature`, `--top-k`, `--top-p`, `--max-new-tokens`, `--num-samples` and `--seed`.

Each run writes `runs/<name>/config.yaml`, `runs/<name>/metrics.csv`, `checkpoints/<name>/best.pt`
(weights) and `checkpoints/<name>/last.pt` (full state for `--resume`).

**Smoke-test result** (M1 Pro, 6.5 minutes, about 1.7 s per step): validation perplexity 588,
against 1752 for the unigram baseline. This shows that the pipeline works; it is not a trained model.

## Train BERT

Masked-LM on WikiText plus the AG News training articles, without their labels.

```bash
# Smoke test: 1000 steps with WikiText-2
python -m scripts.pretrain_bert --small --steps 1000 --eval-every 200 --run-name bert_smoke
```

The flags and output files are the same as for GPT.

**Smoke-test result** (M1 Pro, 8 minutes, about 0.4 s per step). The baseline ignores context:
its loss comes from token frequencies, its accuracy from always guessing the most common token.

| Step | Val MLM loss | Masked-token accuracy |
|---|---|---|
| 0 | 10.42 | 0.0% |
| 200 | 7.33 | 6.9% |
| 400 | 7.00 | 9.2% |
| 600 | 6.86 | 11.0% |
| 800 | 6.79 | 12.0% |
| 1000 | 6.76 | 11.9% |
| *Baseline* | *7.39* | *4.5%* |

## Layout

| Path | Contents |
|---|---|
| `src/model/config.py` | `ModelConfig`, with the "small" defaults |
| `src/model/attention.py` | mask construction, multi-head self-attention (manual and SDPA) |
| `src/model/layers.py` | feed-forward, pre-LN Transformer block, weight init |
| `src/model/embeddings.py` | token, position and segment embeddings |
| `src/model/gpt.py`, `src/model/bert.py` | GPT model and sampling; BERT model, MLM head, pooler |
| `src/data/lm_data.py` | WikiText loading, tokenizing, packed blocks, resumable batches |
| `src/data/mlm_collator.py` | 15% masking with the 80/10/10 rule |
| `src/data/cls_data.py` | AG News with a fixed train/validation split |
| `src/train/trainer.py`, `src/train/run.py` | training loop; CLI flags and run folders |
| `src/train/metrics.py` | losses, perplexity, MLM accuracy, unigram baseline |
| `src/utils/` | seeding, device detection, CSV logging, parameter count |
| `configs/`, `scripts/` | YAML settings; command-line entry points |

## Assumptions

- **Python:** the spec names 3.11. Development uses 3.13, and the code avoids syntax newer than 3.11.
- **Padding masks** are `(batch, seq)` with 1/True for real tokens, as in Hugging Face tokenizers.
- **Padding positions can attend to themselves.** This avoids NaN from a softmax over an all
  `-inf` row. Real tokens never attend to padding.
- **RoPE** is optional in the spec and is not implemented. Positions will be learned embeddings.
- **WikiText articles are packed back to back** with no separator token between them.
- **Unigram baseline** uses training-set token counts with add-one smoothing.
- **Effective batch size is 32** (16 x 2 accumulated) so that training fits in 16 GB.
- **Logging** goes to stdout and CSV. TensorBoard is not used.
- **Mixed precision** is used on CUDA only. That path has not been run, as development is on a Mac.
- **AG News split:** 5% of the training set is held out with a fixed seed. BERT pretraining never
  trains on those articles or on the test set.
- **BERT sequences are packed to full length:** AG News articles are joined with `[SEP]`, so a
  sequence can hold several articles or start mid-article. All tokens use segment 0.
- **BERT validation masks are fixed** once per run, so evaluations are comparable.
