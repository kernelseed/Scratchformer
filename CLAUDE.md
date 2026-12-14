# Project rules
- Spec lives in docs/BUILD_PROMPT.md. Follow its build order; don't skip phases.
- Activate .venv before running anything. Run `pytest` before moving to the next phase.
- Never print, log, or commit tokens. HF auth comes from the cached `hf auth login` only.
- Never push to Hugging Face or GitHub without asking me first. Push to a PRIVATE
  HF repo first; I'll make it public myself.
- Long training runs: write the command and tell me; don't run jobs over 10 minutes.
- Add .venv/, checkpoints/, runs/, *.safetensors to .gitignore.
