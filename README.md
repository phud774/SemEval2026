# SemEval 2026 Task 10: PsyCoMark

This repository contains a maintained implementation of the two systems described in [Dang et al., SemEval 2026](https://aclanthology.org/2026.semeval-1.111.pdf): sliding-window span extraction and emotion-aware conspiracy detection. The `semeval2026/` package is the supported entry point. Legacy experiments and generated artifacts were removed from the current tree; tracked versions remain available in commit `2f241491ef76281d0965b7ff11cf5d89382f9b31`.

## Setup

Use Python 3.10 or newer. Install a PyTorch build appropriate for your CPU/GPU, then:

```bash
pip install -e ".[train,test]"
python -m pytest -q
python -m semeval2026 --help
```

Training RoBERTa-large requires a suitable GPU and downloads pretrained weights on first use. The package does not download models during import or run API-based augmentation automatically.

## Data

Input is UTF-8 JSONL with `_id` and `text`. Subtask 1 training also needs `markers` with `startIndex`, `endIndex`, `type`, and optionally `text`. Character offsets use a half-open interval `[startIndex, endIndex)`. Subtask 2 training needs `conspiracy` (`Yes` or `No`) and `emotion_scores`. `Can't tell` examples are skipped for binary training. Use the rehydrated files; redacted files lack text.

The checked-in `train_rehydrated.jsonl` contains repeated **identical** records. The loader keeps one copy per `_id` and rejects conflicting duplicates. It splits by document before creating windows or adding generated examples. Do not prepare features using validation or test labels. The checked-in `dev_rehydrated.jsonl` has `null` labels; obtain the official public dev labels and join them by ID before training:

```bash
python -m semeval2026 merge-labels --text dev_rehydrated.jsonl --labels dev_public.jsonl --output artifacts/dev_labeled.jsonl
```

The local workspace includes `dev_public.jsonl`; it may be absent from a fresh clone. If unavailable, train on `train_rehydrated.jsonl` alone. Do not pass an unlabeled dev file to training.

`emotion_scores` may be a 28-value array in the `SamLowe/roberta-base-go_emotions` label order or a mapping from emotion name to probability. The `extract-emotions` command produces the named mapping. It uses the emotion model as a fixed feature extractor. For Subtask 2, the 19 selected emotions come from Appendix D, Table 8 of the paper. The 5th and 95th percentile scaler is fit on the training partition and stored in each checkpoint.

## Subtask 1: span extraction

The defaults match the paper: RoBERTa-large, 64 content tokens per window, stride 32, maximum span width 20, focal loss (α=0.8, γ=2), AdamW at `2e-5`, batch size 32, and five epochs. The span representation uses start, end, CLS, and a learned width embedding as in Equation 1. The paper's experimental setup text mentions only the first three components; this implementation follows its equation. Scores for a candidate present in several windows are combined by `max`. Ensembles average scores over **all** models, including zero for an absent candidate, then apply threshold 0.45.

```bash
python -m semeval2026 train-spans --data train_rehydrated.jsonl artifacts/dev_labeled.jsonl --output-dir artifacts/spans --seeds 11 22 33 44 55 66 77
python -m semeval2026 predict-spans --input test_rehydrated.jsonl --checkpoints artifacts/spans/spans_seed*.pt --output artifacts/spans.jsonl
```

Checkpoint globs are expanded by the CLI, including on PowerShell. Predictions contain `_id`, `conspiracy: null`, and `markers`.

## Subtask 2: conspiracy detection

The classifier uses RoBERTa-large CLS, a linear/ReLU projection of the 19 emotion features, a **scalar** sigmoid gate, and BCEWithLogitsLoss. The defaults are AdamW at `2e-6`, batch size 16, and three epochs. Multiple seeds are combined by unweighted majority vote; ties predict `No`. The paper reports 12 models and optional few-shot augmentation, which can be supplied as JSONL after the validation split. Augmented examples require their own IDs and emotion features.

```bash
python -m semeval2026 extract-emotions --input train_rehydrated.jsonl --output artifacts/train_emotions.jsonl
python -m semeval2026 extract-emotions --input artifacts/dev_labeled.jsonl --output artifacts/dev_emotions.jsonl
python -m semeval2026 extract-emotions --input test_rehydrated.jsonl --output artifacts/test_emotions.jsonl
python -m semeval2026 train-detection --data artifacts/train_emotions.jsonl artifacts/dev_emotions.jsonl --output-dir artifacts/detection --seeds 11 22 33 44 55 66 77 88 99 101 102 103
python -m semeval2026 predict-detection --input artifacts/test_emotions.jsonl --checkpoints artifacts/detection/detection_seed*.pt --output artifacts/detection.jsonl
python -m semeval2026 combine --spans artifacts/spans.jsonl --detection artifacts/detection.jsonl --output artifacts/submission.jsonl
```

For augmentation, pass `--augmentation path/to/generated_with_emotions.jsonl` to `train-detection`. Generated examples are **optional**, and API credentials are not needed for this pipeline. The archived generation scripts can be inspected with `git show 2f24149:PreProcessingData/groq/main.py`.

## Reproducibility notes

- Each checkpoint contains its model weights, encoder name, random seed, split seed, preprocessing settings, and (for Subtask 2) emotion scaler. New checkpoints use this format; legacy `.pt` files and notebooks may use different architectures and are not directly loadable.
- The default is one seed for a quick run. Use the paper's seven span seeds or twelve detection seeds explicitly, as shown above. The paper does not publish the exact seed list or every preprocessing choice, so matching its leaderboard scores is not guaranteed.
- Selection uses the lowest validation loss, with the labeled train/dev data resplit 80/20. If the official evaluation scripts and references are available, evaluate the generated JSONL with those scripts. The local workspace also contains `eval_token.py` and `eval_binary.py`; they are not part of the tracked repository. No test-set scores are claimed by this refactor.
