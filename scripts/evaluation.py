# Evaluation script that runs the final model (models/uncased) on test.csv,
# compares the predictions with the ground-truth labels, and saves the
# evaluation results.

# Code is largely based on train.py file.

# ---------------------------------------------------------------------------
# Disclaimer: This code was made with the assistance of GitHub Copilot.
# Any code that was generated/modified by Copilot will be disclosed using
# comments. Any code without a Copilot disclaimer was written by me or a
# team member.
#
# Prompt: Help finish this evaluation script. It is supposed to run the final
# model (located in the uncased folder) on test.csv, compare the predictions
# with the ground-truth labels, and save the evaluation results.
#
# Please note that the uncased_test_report.txt and uncased_test.json files
# were created as artifacts of the AI prompt execution.
# ---------------------------------------------------------------------------

from pathlib import Path
import argparse
import ast
import json # import added by Copilot
import sys
import pandas as pd
import torch # import added by Copilot
from torch.utils.data import DataLoader # import added by Copilot
from seqeval.metrics import classification_report

# Transformers import corrected by Copilot
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification
)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.labels import ENTITY_TYPES, id2label, label2id
from src.windows import MAX_LENGTH, STRIDE, aggregate_word_logits, encode_windows

DEFAULT_MODEL = REPO_ROOT / "models" / "uncased" # Code corrected by Copilot

def load_split(path, n_docs, seed, exclude_prompts=(), only_prompts=None):
    """Read a raw CSV and return (tokens, labels) docs; n_docs=0 keeps all.

    exclude_prompts / only_prompts filter rows by prompt_id (template).
    """
    df = pd.read_csv(path, usecols=["document", "tokens", "labels", "prompt_id"])
    if exclude_prompts:
        df = df[~df["prompt_id"].isin(exclude_prompts)]
    if only_prompts is not None:
        df = df[df["prompt_id"].isin(only_prompts)]
    if n_docs and n_docs < len(df):
        df = df.sample(n=n_docs, random_state=seed)
    docs = []
    for _, row in df.iterrows():
        tokens = ast.literal_eval(row["tokens"])
        labels = ast.literal_eval(row["labels"])
        assert len(tokens) == len(labels), row["document"]
        docs.append({"document": row["document"], "tokens": tokens, "labels": labels})
    return docs

def encode_docs(docs, tokenizer, max_length=MAX_LENGTH, stride=STRIDE):
    """Window-encode every doc. Returns features, per-window metas, per-window doc index."""
    features, metas, doc_index = [], [], []
    for i, doc in enumerate(docs):
        f, m = encode_windows(tokenizer, doc["tokens"], doc["labels"], label2id, max_length, stride)
        features.extend(f)
        metas.extend(m)
        doc_index.extend([i] * len(f))
    return features, metas, doc_index

def doc_level_sequences(logits, docs, metas, doc_index):
    """Turn per-window logits into per-document (gold, predicted) BIO sequences."""
    by_doc = {}
    for w, d in enumerate(doc_index):
        by_doc.setdefault(d, []).append(w)
    true_seqs, pred_seqs = [], []
    for d, doc in enumerate(docs):
        windows = by_doc[d]
        word_logits, missing = aggregate_word_logits(
            len(doc["tokens"]), [logits[w] for w in windows], [metas[w] for w in windows]
        )
        assert not missing, f"doc {doc['document']}: words without subwords {missing[:5]}"
        true_seqs.append(list(doc["labels"]))
        pred_seqs.append([id2label[int(i)] for i in word_logits.argmax(-1)])
    return true_seqs, pred_seqs

def make_compute_metrics(docs, metas, doc_index):
    """compute_metrics closure: document-level entity P/R/F1, overall and per type.

    Relies on Trainer returning eval predictions in dataset order (it does:
    sequential sampler; do not enable group_by_length).
    """

    def compute_metrics(eval_pred):
        logits = eval_pred.predictions
        assert len(logits) == len(metas), (len(logits), len(metas))
        true_seqs, pred_seqs = doc_level_sequences(logits, docs, metas, doc_index)
        rep = classification_report(true_seqs, pred_seqs, output_dict=True, zero_division=0)
        out = {
            "precision": rep["micro avg"]["precision"],
            "recall": rep["micro avg"]["recall"],
            "f1": rep["micro avg"]["f1-score"],
            "macro_f1": rep["macro avg"]["f1-score"],
        }
        for t in ENTITY_TYPES:
            out[f"f1_{t}"] = rep.get(t, {}).get("f1-score", 0.0)
        return out

    return compute_metrics

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "raw"))
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to the trained model directory") # Model argument added by Copilot
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--run-name", default="uncased_test", help="Prefix for the saved result files") # Run-name argument added by Copilot
    ap.add_argument("--results-dir", default=str(REPO_ROOT / "docs" / "results"))
    ap.add_argument("--max-length", type=int, default=MAX_LENGTH)
    ap.add_argument("--stride", type=int, default=STRIDE, help="overlap between windows, in subwords")
    args = ap.parse_args()
    # Numerous unnesessary arguments were removed by Copilot

    data_path = Path(args.data_dir) / "test.csv"
    # ---------------------------------------------------------------------------
    # All code below this comment was written by Copilot (unless otherwise noted)
    test_docs = load_split(data_path, 0, seed=42)
    if not test_docs:
        raise ValueError(f"No test documents found in {data_path}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(args.model)
    features, metas, doc_index = encode_docs(test_docs, tokenizer, args.max_length, args.stride)
    print(f"test: {len(test_docs)} documents -> {len(features)} windows")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    data_loader = DataLoader(
        features,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=DataCollatorForTokenClassification(tokenizer),
    )
    window_logits = []
    with torch.inference_mode():
        for batch in data_loader:
            model_inputs = {
                key: value.to(device)
                for key, value in batch.items()
                if key in tokenizer.model_input_names
            }
            batch_logits = model(**model_inputs).logits.cpu().numpy()
            lengths = batch["attention_mask"].sum(dim=1).tolist()
            window_logits.extend(logits[:length] for logits, length in zip(batch_logits, lengths))

    true_seqs, pred_seqs = doc_level_sequences(window_logits, test_docs, metas, doc_index)
    report = classification_report(true_seqs, pred_seqs, digits=4, zero_division=0)
    report_dict = classification_report(true_seqs, pred_seqs, output_dict=True, zero_division=0)
    print(report)

    micro = report_dict.get("micro avg", {})
    macro = report_dict.get("macro avg", {})
    per_type = {
        entity_type: {
            metric: round(float(report_dict.get(entity_type, {}).get(metric, 0.0)), 4)
            for metric in ("precision", "recall", "f1-score", "support")
        }
        for entity_type in ENTITY_TYPES
    }
    results = {
        "run_name": args.run_name,
        "model": str(Path(args.model)),
        "test_file": str(data_path),
        "test_docs": len(test_docs),
        "test_windows": len(features),
        "max_length": args.max_length,
        "stride": args.stride,
        "precision": round(float(micro.get("precision", 0.0)), 4),
        "recall": round(float(micro.get("recall", 0.0)), 4),
        "f1": round(float(micro.get("f1-score", 0.0)), 4),
        "macro_f1": round(float(macro.get("f1-score", 0.0)), 4),
        "per_type": per_type,
    }

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"{args.run_name}.json"
    report_path = results_dir / f"{args.run_name}_report.txt"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    report_path.write_text(report, encoding="utf-8")
    print(f"Saved evaluation results to {json_path} and {report_path}")
    # ---------------------------------------------------------------------------

# Below code was not written by Copilot
if __name__ == "__main__":
    main()