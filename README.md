# Self alignment code

This repository contains code for a safety alignment pipeline: generate prompt
pools, iteratively refine safety guidelines, build SFT and DPO data, train LoRA
adapters, and evaluate safety and over-refusal.

## Layout

- `src/data_generation/`: generate, label, and filter prompt pools.
- `src/iter_refine/`: generate and refine guidelines using training errors and
  validation scores.
- `src/distill/`: use the final guideline to construct SFT examples and DPO pairs.
- `src/training/`: train SFT and DPO LoRA adapters.
- `src/inference/`: run the base model and guideline-conditioned inference.
- `src/evaluation/`: evaluate responses and compute safety metrics.

## Local data and credentials

The `data/` directory, generated prompts, model outputs, checkpoints, and local
environment files are excluded from Git. Supply your own data before running the
pipeline. The scripts expect JSON arrays with these fields:

| Input | Required fields |
| --- | --- |
| `data/seed/mini_train.json` | `adversarial`, `data_type` |
| `data/eval/mini_test.json` | `adversarial`, `data_type` |
| Generated prompt pools | `adversarial`, `data_type` |

`data_type` distinguishes harmful from benign prompts; the current scripts use
`"harmful" in data_type` for this distinction. The seed and evaluation JSON
files in this local workspace are not part of the public repository.

The self model is served through an OpenAI-compatible API, typically a local
vLLM server. Set `SELF_MODEL_NAME`, `SELF_MODEL_BASE_URL`, and
`SELF_MODEL_API_KEY` in your shell as needed. External evaluation uses
`EVAL_MODEL`, `EVAL_BASE_URL`, and `EVAL_API_KEY` (or `OPENAI_API_KEY`). Do not
commit actual keys or `.env` files.

Run each stage from its own directory because scripts use relative paths. For
example, after supplying the data and serving the model:

```bash
cd src/data_generation
python shell.py

cd ../iter_refine
python shell.py
```

See `src/distill/README.md` for the subsequent SFT and DPO data preparation.
