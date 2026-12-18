"""Package a trained model for the Hugging Face Hub, check it, and optionally upload it.

Without --push this only writes export/<target>/ and uploads nothing. Uploads always go to a
PRIVATE repo, using the cached `hf auth login`.

Examples:
  python -m scripts.publish_hf gpt
  python -m scripts.publish_hf classifier --backbone bert_scratch
  python -m scripts.publish_hf space
  python -m scripts.publish_hf gpt --push --repo-id pravinai/Scratchformer
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

import torch
from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError
from tokenizers import Tokenizer

from src.data.cls_data import AGNEWS_LABELS
from src.hub import ClassifierForHub, GPTForHub, classifier_for_hub, gpt_for_hub
from src.model.gpt import GPTModel
from src.train.backbones import build_classifier, load_pretrained, token_setup
from src.train.metrics import perplexity
from src.utils.logging import count_parameters
from src.utils.seed import set_seed

EXPORT = Path("export")
GITHUB = "https://github.com/kernelseed/Scratchformer"
PROMPTS = ["The history of the city", "The film was released in", "Scientists discovered that"]
SNIPPET = """```python
import sys
from huggingface_hub import snapshot_download

path = snapshot_download("REPO_ID")  # set this to the id of this repo
sys.path.insert(0, path)  # the model code ships in this repo, under src/
{body}```
"""


def copy_code(out: Path) -> None:
    """Ship the license and only the source files needed to load the model."""
    for source in [Path("LICENSE"), Path("src/__init__.py"), Path("src/hub.py"), *Path("src/model").glob("*.py")]:
        (out / source).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, out / source)


def best_val_loss(run_dir: Path) -> float:
    with (run_dir / "metrics.csv").open() as f:
        return min(float(r["value"]) for r in csv.DictReader(f) if r["name"] == "val_loss")


def card(title: str, tags: list[str], dataset: str, body: str) -> str:
    """A model card: YAML metadata followed by Markdown."""
    meta = ["---", "license: mit", "language: en", "library_name: pytorch", f"datasets: [{dataset}]", "tags:"]
    source = f"Code, tests and full results: [{GITHUB.removeprefix('https://')}]({GITHUB})"
    return "\n".join([*meta, *(f"- {t}" for t in tags), "---", "", f"# {title}", "", source, "", body])


def comparison_table(this_model: str) -> str:
    """The AG News comparison of all backbones run so far, with this model's row in bold."""
    path = Path("results/agnews/comparison.csv")
    if not path.exists():
        return ""
    with path.open() as f:
        rows = list(csv.DictReader(f))
    lines = ["| Model | Test accuracy | Macro-F1 | Parameters | Training time |", "|---|---|---|---|---|"]
    for r in rows:
        cells = [r["model"], f"{float(r['test_acc']):.1%}", f"{float(r['test_macro_f1']):.3f}",
                 f"{r['params_m']}M", f"{r['train_minutes']} min"]
        if r["model"] == this_model:
            cells = [f"**{c}**" for c in cells]
        lines.append("| " + " | ".join(cells) + " |")
    note = "`bert_random` is the same model without pretraining; `hf_bert` is Google's pretrained `bert-base-uncased`."
    return "\n## How it compares\n\nSame data, splits and settings for every model.\n\n" + "\n".join(lines) + f"\n\n{note}\n"


def export_gpt(ckpt: Path, out: Path) -> None:
    model = load_pretrained(ckpt, GPTModel, dropout=0.0).eval()
    tokenizer = Tokenizer.from_pretrained("gpt2")
    gpt_for_hub(model).save_pretrained(out)
    tokenizer.save(str(out / "tokenizer.json"))
    copy_code(out)

    loaded = GPTForHub.from_pretrained(out).eval()
    ids = torch.randint(0, model.cfg.vocab_size, (2, 64))
    if not torch.equal(loaded(ids), model(ids)):
        raise RuntimeError("the exported model does not reproduce the checkpoint")

    set_seed(42)
    samples = []
    for prompt in PROMPTS:
        row = loaded.generate(torch.tensor([tokenizer.encode(prompt).ids]), 60, 0.8, 50, 0.95)
        samples.append("> " + tokenizer.decode(row[0].tolist()).replace("\n", "\n> "))
    cfg, loss = model.cfg, best_val_loss(Path("runs") / ckpt.parent.name)
    body = f"""Scratchformer is a {count_parameters(model) / 1e6:.0f}M-parameter GPT-style language model, written from scratch in PyTorch and trained on
WikiText-103 as a learning project. It writes Wikipedia-like text that is often wrong or
incoherent. It is not a source of facts and has had no safety tuning.

- **Architecture:** {cfg.n_layers} pre-LN blocks, width {cfg.d_model}, {cfg.n_heads} heads, context {cfg.max_seq_len} tokens, GPT-2 tokenizer
- **Validation perplexity (WikiText-103):** {perplexity(loss):.1f} (loss {loss:.3f}), over GPT-2 tokens, so not
  comparable with published word-level results

## Use

""" + SNIPPET.format(body="""import torch
from tokenizers import Tokenizer
from src.hub import GPTForHub

model = GPTForHub.from_pretrained(path).eval()
tokenizer = Tokenizer.from_file(f"{path}/tokenizer.json")
ids = torch.tensor([tokenizer.encode("The history of the city").ids])
print(tokenizer.decode(model.generate(ids, 60, 0.8, top_k=50, top_p=0.95)[0].tolist()))
""") + "\n## Samples\n\nFirst output for each prompt, not hand-picked (temperature 0.8, top-k 50, top-p 0.95).\n" \
        "The spaces around punctuation, headings such as `= = Reception = =` and numbers such as `13 @,@ 000` " \
        "(13,000) copy the formatting of WikiText, the training text.\n\n"
    title = "Scratchformer"
    text = card(title, ["text-generation", "from-scratch"], "Salesforce/wikitext", body + "\n\n".join(samples))
    (out / "README.md").write_text(text + "\n")


def export_classifier(backbone: str, ckpt: Path, args: argparse.Namespace, out: Path) -> None:
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model = build_classifier(backbone, len(AGNEWS_LABELS), 0.0, args.bert_ckpt, args.gpt_ckpt)
    model.load_state_dict(state["model"])
    model.eval()
    setup = token_setup(backbone)
    arch = "gpt" if backbone == "gpt_scratch" else "bert"
    classifier_for_hub(model, arch, AGNEWS_LABELS).save_pretrained(out)
    setup.tokenizer.save(str(out / "tokenizer.json"))
    copy_code(out)

    ids = torch.randint(0, model.backbone.cfg.vocab_size, (2, 64))
    mask = torch.arange(64).expand(2, 64) < torch.tensor([[64], [40]])
    if not torch.equal(ClassifierForHub.from_pretrained(out).eval()(ids, mask), model(ids, mask)):
        raise RuntimeError("the exported model does not reproduce the checkpoint")

    result = json.loads(Path(f"results/agnews/{backbone}.json").read_text())
    special = "" if arch == "gpt" else "ids = [101] + ids[:126] + [102]  # [CLS] ... [SEP]\n"
    corpus = "WikiText-103" + ("" if arch == "gpt" else " and unlabeled AG News training text")
    body = f"""Sorts English news into {", ".join(AGNEWS_LABELS)}. A {arch.upper()}-style model written from scratch in
PyTorch, pretrained on {corpus}, then fine-tuned on AG News. A learning project.

- **Test accuracy:** {result["test_acc"]:.1%}
- **Test macro-F1:** {result["test_macro_f1"]:.3f}
- **Parameters:** {result["params_m"]}M

It was trained on short news from the mid-2000s and always picks one of the four labels, so
expect mistakes on other kinds of text.
{comparison_table(backbone)}
## Use

""" + SNIPPET.format(body=f"""import torch
from tokenizers import Tokenizer
from src.hub import ClassifierForHub

model = ClassifierForHub.from_pretrained(path).eval()
tokenizer = Tokenizer.from_file(f"{{path}}/tokenizer.json")
ids = tokenizer.encode("Stocks fell sharply on Monday.", add_special_tokens=False).ids[:128]
{special}ids = torch.tensor([ids])
print(model.labels[model(ids, torch.ones_like(ids, dtype=torch.bool)).argmax().item()])
""")
    title = "Scratchformer AG News"
    text = card(title, ["text-classification", "from-scratch"], "fancyzhx/ag_news", body)
    (out / "README.md").write_text(text)


def export_space(out: Path) -> None:
    """Bundle the app with both exported models, so a private Space needs no access token."""
    for source in Path("space").iterdir():
        if source.is_file() and not source.name.startswith("."):
            shutil.copy(source, out / source.name)
    copy_code(out)
    for name in ("gpt", "classifier"):
        if not (EXPORT / name / "model.safetensors").exists():
            raise SystemExit(f"export {name} first: python -m scripts.publish_hf {name}")
        (out / "models" / name).mkdir(parents=True)
        for file in ("config.json", "model.safetensors", "tokenizer.json"):
            shutil.copy(EXPORT / name / file, out / "models" / name / file)


def push(folder: Path, repo_id: str, repo_type: str) -> None:
    """Upload to a private repo. Refuses to touch a repo that is already public."""
    api = HfApi()
    try:
        if not api.repo_info(repo_id, repo_type=repo_type).private:
            raise SystemExit(f"{repo_id} exists and is public. Refusing to upload.")
    except RepositoryNotFoundError:
        sdk = "gradio" if repo_type == "space" else None
        api.create_repo(repo_id, repo_type=repo_type, private=True, space_sdk=sdk)
    junk = [".DS_Store", "**/.DS_Store", "**/__pycache__/**"]
    api.upload_folder(folder_path=folder, repo_id=repo_id, repo_type=repo_type, ignore_patterns=junk)
    print(f"uploaded to private {repo_type} {repo_id}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("target", choices=["gpt", "classifier", "space"])
    p.add_argument("--backbone", choices=["bert_scratch", "gpt_scratch"], default="bert_scratch")
    p.add_argument("--bert-ckpt", type=Path, default=Path("checkpoints/bert_50m/best.pt"))
    p.add_argument("--gpt-ckpt", type=Path, default=Path("checkpoints/gpt_50m/best.pt"))
    p.add_argument("--cls-ckpt", type=Path, help="default: checkpoints/cls_<backbone>/final/best.pt")
    p.add_argument("--push", action="store_true", help="upload after exporting")
    p.add_argument("--repo-id", help="required with --push, e.g. USER/NAME")
    args = p.parse_args()
    if args.push and not args.repo_id:
        p.error("--push needs --repo-id")

    out = EXPORT / args.target
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    if args.target == "gpt":
        export_gpt(args.gpt_ckpt, out)
    elif args.target == "classifier":
        ckpt = args.cls_ckpt or Path(f"checkpoints/cls_{args.backbone}/final/best.pt")
        export_classifier(args.backbone, ckpt, args, out)
    else:
        export_space(out)
    card_path = out / "README.md"
    if args.repo_id and card_path.exists():
        text = card_path.read_text().replace('"REPO_ID")  # set this to the id of this repo', f'"{args.repo_id}")')
        card_path.write_text(text)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"exported and checked: {out} ({size:.0f} MB)")
    if args.push:
        push(out, args.repo_id, "space" if args.target == "space" else "model")


if __name__ == "__main__":
    main()
