# Build Prompt: Transformer from Scratch (GPT → BERT) + Text Classification Fine-tune

## Role & goal
You are a senior ML engineer. Build, in PyTorch and from first principles, a modular
Transformer library that supports BOTH:
1. A GPT-style decoder-only language model (causal self-attention, next-token prediction)
2. A BERT-style encoder-only model (bidirectional self-attention, masked-LM pretraining)

Then fine-tune the BERT-style model on a public text-classification dataset and compare
it against (a) the GPT model with a classification head and (b) a pretrained Hugging Face
`bert-base-uncased` baseline.

"From scratch" means: no `nn.Transformer`, `nn.MultiheadAttention`, or HF model classes
in the core library. Allowed: `torch`, `torch.nn` primitives (Linear, Embedding,
LayerNorm, Dropout), `torch.nn.functional.scaled_dot_product_attention` ONLY as an
optional fast path behind a flag. The manual attention implementation is the default
and must match the fast path numerically (test it). Tokenizers and `datasets` from
Hugging Face are allowed for data loading and tokenization only.

## Constraints
- Python 3.11, PyTorch 2.x. Must run on a single GPU (≤16 GB), Apple MPS, or CPU (slow).
- Auto-detect the device; support bf16/fp16 autocast on CUDA.
- Fully reproducible: global seed, deterministic data splits, config saved with every run.
- Type hints, docstrings on public classes, no notebooks for core code.

## Repository layout
transformer_from_scratch/
  configs/            # YAML: gpt_small.yaml, bert_small.yaml, finetune_agnews.yaml
  src/
    model/
      attention.py    # MultiHeadSelfAttention (manual + SDPA path), mask handling
      layers.py       # FeedForward (GELU), TransformerBlock (pre-LN, residuals, dropout)
      embeddings.py   # token + learned positional (and optional RoPE), segment emb for BERT
      gpt.py          # GPTModel: causal mask, LM head with weight tying, generate()
      bert.py         # BERTModel: bidirectional mask + padding mask, MLM head, pooler
      heads.py        # ClassificationHead (CLS pooling for BERT, last-token pooling for GPT)
    data/
      lm_data.py      # pretraining corpus → packed fixed-length blocks
      mlm_collator.py # 15% masking: 80% [MASK] / 10% random / 10% unchanged
      cls_data.py     # classification dataset, padding, attention masks
    train/
      trainer.py      # generic loop: AdamW, warmup+cosine LR, grad clip, grad accum,
                      # AMP, checkpoint/resume, eval every N steps, early stopping
      metrics.py      # perplexity, MLM accuracy, accuracy, macro-F1, confusion matrix
    utils/            # seed, logging (stdout + CSV/TensorBoard), param counting
  scripts/
    pretrain_gpt.py
    pretrain_bert.py
    finetune_cls.py   # --backbone {bert_scratch, gpt_scratch, hf_bert}
    generate.py       # sample text from GPT (temperature, top-k, top-p)
  tests/
  README.md

## Architecture spec (shared core)
- Pre-LayerNorm blocks: x = x + Attn(LN(x)); x = x + FFN(LN(x)); final LayerNorm.
- Multi-head attention: fused QKV projection, split heads, scaled dot-product,
  additive mask (−inf), softmax, attention dropout, output projection.
- Mask logic is the ONLY difference between GPT and BERT attention:
  GPT = causal (lower-triangular) + optional padding mask; BERT = padding mask only.
- FFN: Linear(d, 4d) → GELU → Linear(4d, d) → Dropout.
- Init: normal(0, 0.02); scale residual projections by 1/sqrt(2·n_layers) (GPT-2 style).
- Weight tying between token embedding and LM/MLM output layer.

Default "small" config (trainable in about 1–2 hours on one consumer GPU):
  n_layers=6, d_model=384, n_heads=6, d_ff=1536, max_seq_len=256, dropout=0.1

## Phase 1 — GPT pretraining
- Corpus: WikiText-103 (raw) via HF `datasets`; fall back to WikiText-2 with `--small`.
- Tokenizer: GPT-2 BPE (`tiktoken` or HF `gpt2` tokenizer).
- Objective: next-token cross-entropy, packed contiguous blocks.
- Report train/val loss and perplexity; save best checkpoint.
- `generate.py` must produce coherent-ish text samples from a prompt.

## Phase 2 — BERT-style pretraining
- Reuse the SAME block classes; switch to a bidirectional mask.
- Tokenizer: `bert-base-uncased` WordPiece (gives [CLS], [SEP], [MASK], [PAD]).
- Add segment embeddings (single-segment use is fine; NSP not required).
- Objective: MLM with the 80/10/10 masking rule, loss only on masked positions.
- Same corpus as Phase 1 plus the unlabeled text from the classification train split.
- Report MLM loss and masked-token accuracy.

## Phase 3 — Fine-tuning for text classification
- Dataset: AG News (4 classes, about 120k train / 7.6k test). Hold out 5% of train
  for validation. Optional second run: IMDb (binary sentiment) or SST-2 via `--dataset`.
- Head: dropout → Linear on the [CLS] representation (BERT) or last non-pad token (GPT).
- Fine-tune settings: LR 2e-5 to 5e-5 (sweep 3 values), batch 32, 3–4 epochs,
  10% warmup, weight decay 0.01, max_len 128. Option to freeze the backbone
  (linear probe) vs full fine-tune.
- Run all three backbones with identical data/splits/hyperparameters:
    1. bert_scratch (Phase 2 checkpoint)
    2. gpt_scratch (Phase 1 checkpoint + classification head)
    3. hf_bert (pretrained bert-base-uncased, the upper-bound reference)
  Also run bert_scratch with RANDOM init (no pretraining) to measure what
  pretraining contributed.
- Report: test accuracy, macro-F1, confusion matrix, training time, parameter count,
  in a single comparison table (Markdown + CSV).

## Required tests (pytest)
1. Shape tests for every module at batch=2, seq=16.
2. Causal leakage test: changing token t+1 must not change GPT outputs at positions ≤ t.
3. BERT bidirectionality test: changing a later token DOES change earlier outputs.
4. Padding test: outputs for real tokens are unchanged when extra padding is added.
5. Manual attention ≈ SDPA fast path (atol 1e-5 in fp32).
6. Overfit test: each model drives loss near zero on one tiny batch within 200 steps.
7. MLM collator: masking ratio ≈ 15% and the 80/10/10 split holds statistically.

## Deliverables & acceptance criteria
- All tests pass; `README.md` documents setup, each script's CLI, and expected runtimes.
- GPT small: WikiText-2 val perplexity clearly below a unigram baseline;
  sample generations included in README.
- BERT small: MLM masked-token accuracy reported and rising across training.
- AG News: pretrained bert_scratch beats random-init bert_scratch; results table
  includes all backbones. (Rough target: ≥88% for bert_scratch, ≥94% for hf_bert.)
- A short RESULTS.md explaining why bidirectional encoders usually beat decoder-only
  models of equal size on classification, backed by the numbers from this run.

## Working style
- Build in this order: attention + blocks → tests → GPT → Phase 1 → BERT → Phase 2
  → classification → comparison. Run the tests before moving to the next stage.
- Keep each file focused; no file over about 300 lines.
- When an assumption has to be made, state it in the README rather than asking.