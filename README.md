# CSC 671 PII Detection

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

## Small training run (issue #2)

Trains `distilbert-base-cased` on a 200-doc train / 50-doc val sample of `data/raw/` and saves the model and tokenizer to `models/distilbert-small/`:

```bash
python scripts/train_small.py
```

Options: `--train-docs`, `--val-docs` (0 = all), `--epochs`, `--lr`, `--batch-size`, `--output`.

## Full training run (issue #5)

Trains `distilbert-base-cased` on the full train split, evaluates on validation every epoch, and keeps the checkpoint with the best validation entity-level F1:

```bash
python scripts/train.py                          # defaults: 5 epochs, lr 5e-5, batch 8 -> models/full_baseline/
python scripts/train.py --lr 3e-5 --run-name lr3e-5
```

- **Long documents:** split into overlapping windows of 512 subwords with a 128-subword overlap (`src/windows.py`). Training uses every window.
- **Validation is document-level:** each word's logits are averaged over all windows that contain it, then seqeval scores whole documents. Nothing is truncated or double-counted.
- **Outputs:** the best model + tokenizer, `train_info.json` (hyperparameters, per-epoch metrics, loss curve, runtime, GPU) and `val_report.txt` in `models/<run-name>/`. A copy of the summary goes to `docs/results/<run-name>.json` (tracked) for the experiment table. Results are written up in `docs/training.md`.
- The test split is never used for training or model selection.

## Final test-set evaluation
# (This block of the README was written by Copilot, please see evaluation.py file for full disclaimer.)

Run the final uncased model against the labeled test split:

```bash
python scripts/evaluation.py
```

The script evaluates all documents in `data/raw/test.csv` using document-level
entity precision, recall, and F1, and saves a JSON summary and full seqeval
report as `docs/results/uncased_test.json` and
`docs/results/uncased_test_report.txt`. Use `--model`, `--data-dir`,
`--results-dir`, or `--run-name` to change the inputs or output location.

## Tuning and final model (issue #8)

The final model is `distilbert-base-uncased` trained with the same recipe (`python scripts/train.py --run-name uncased --model-name distilbert-base-uncased`): validation F1 0.985 vs 0.973 for the cased baseline, and 0.967 vs 0.942 on an unseen prompt style. See `docs/tuning.md` for how it was chosen and `docs/experiments.md` for every run.

- `scripts/tune_sweep.sh`: one-change-at-a-time sweep (seeds, epochs, lr, batch size, class weights, uncased)
- `scripts/train.py` options: `--model-name`, `--class-weights sqrt --weight-cap N`, `--max-length`, `--stride`, `--holdout-prompt-ids ...`
- `scripts/holdout_check.sh`: drops prompt style 0/4 from train/val and scores on it (generalization check)
- `scripts/tune_threshold.py`: `O`-threshold sweep with 2-fold validation halves
- `scripts/experiment_table.py`: rebuilds `docs/experiments.md` from `docs/results/*.json`

The label set lives in `src/labels.py` (13 BIO tags). The checkpoint's `config.json` stores `id2label`, so any checkpoint directory loads with `AutoModelForTokenClassification.from_pretrained(<dir>)`.

**Inference input:** the training `tokens` are whitespace-split words with punctuation attached (e.g. `"Feng,"`). Split raw text with `text.split()` and tokenize with `is_split_into_words=True`; read each word's label from its first subword.


## Inference
Final model: distilbert-base-uncased
Validation F1: 0.985

```bash
python  scripts/predict.py --model models/uncased  "My name is John Smith and my email is john@example.com."
```

Optional redaction mode:

```bash
python scripts/predict.py --model models/uncased  --redact "My name is John Smith and my email is john@example.com."
```

The inference script supports:

- highlighted PII spans
- JSON output with `type`, `text`, `start`, and `end`
- optional PII redaction
- sliding-window inference for inputs longer than 512 subword tokens

Example prompts are available in `tests/examples.txt`.

The script loads the tokenizer and model from the checkpoint directory, merges BIO predictions into complete PII spans, and prints the detected entity type, character offsets, and highlighted text.

Long inputs are handled with sliding-window inference so text beyond the first 512 subword tokens can also be processed.

## Web UI

A simple Gradio demo is available in scripts/app.py.

Run it from the project root:

python scripts/app.py

Then open the local URL shown in the terminal (usually http://127.0.0.1:7860) in a browser.

## Regex Baseline

A simple regex-based baseline is provided for detecting:

- `EMAIL`
- `PHONE_NUM`
- `URL_PERSONAL`


### Compile

From the project root directory:

```powershell
g++ scripts/regex_cli.cpp scripts/regex_base.cpp -o regex_cli
```



### Evaluate on the Test Set

```powershell
python scripts/regex_eval.py
```
