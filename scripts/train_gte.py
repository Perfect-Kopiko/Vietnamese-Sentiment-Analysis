"""Frozen GTE CLS embeddings and logistic regression for education sentiment."""

import argparse
import hashlib
import json
import time
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedShuffleSplit
from transformers import AutoModel, AutoTokenizer


@torch.inference_mode()
def embeddings(texts, model, tokenizer, batch_size):
    # Group similar lengths to reduce padding on CPU and small GPUs.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    chunks = []
    for start in range(0, len(order), batch_size):
        batch = [texts[i] for i in order[start:start + batch_size]]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=128,
                           return_tensors="pt").to(model.device)
        vectors = model(**inputs).last_hidden_state[:, 0].float()
        chunks.append(torch.nn.functional.normalize(vectors).cpu().numpy())
    return np.concatenate(chunks)[np.argsort(order)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Alibaba-NLP/gte-multilingual-base")
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--learning-curve", action="store_true",
                        help="Compare nested NEU training subsets on UIT validation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(min(6, torch.get_num_threads()))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.model == "tfidf":
        from src.models.tfidf_baseline import build_pipeline
        config = json.loads(Path("reports/tfidf/selection.json").read_text())["config"]
        features = build_pipeline(config, use_segment=True)[:-1]
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModel.from_pretrained(args.model, dtype=torch.float32).to(device).eval()

    def encode(texts, training=False):
        if args.model == "tfidf":
            return features.fit_transform(texts) if training else features.transform(texts)
        cache = Path(".cache/gte-vectors")
        cache.mkdir(exist_ok=True)
        revision = getattr(model.config, "_commit_hash", None)
        metadata = Path(args.model) / ".cache/huggingface/download/model.safetensors.metadata"
        if metadata.exists():
            revision = metadata.read_text().splitlines()[0]
        if not revision:
            return embeddings(texts, model, tokenizer, args.batch_size)
        key = hashlib.sha256(json.dumps([revision, 128, device, texts]).encode()).hexdigest()
        path = cache / f"{key}.npy"
        if path.exists():
            return np.load(path)
        vectors = embeddings(texts, model, tokenizer, args.batch_size)
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as temp:
            np.save(temp, vectors)
        Path(temp.name).replace(path)
        return vectors
    args.output.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(args.data / "train.csv")
    if args.learning_curve and args.model == "tfidf":
        parser.error("--learning-curve requires frozen GTE features")
    x = encode(train.text.tolist(), training=True)
    if args.model == "tfidf":
        joblib.dump(features, args.output / "features.joblib")
    classifier = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    classifier.fit(x, train.label)
    joblib.dump(classifier, args.output / "classifier.joblib")
    report = {"model": args.model, "data": str(args.data), "train_rows": len(train),
              "batch_size": args.batch_size, "device": device}
    for split in (["validation", "test"] if args.test else ["validation"]):
        df = pd.read_csv(args.data / f"{split}.csv")
        if "source" not in df:
            df["source"] = "uit"
        report[split] = {}
        for source, group in df.groupby("source"):
            start = time.perf_counter()
            vectors = encode(group.text.tolist())
            pred = classifier.predict(vectors)
            metrics = classification_report(group.label, pred, labels=[0, 1, 2], output_dict=True, zero_division=0)
            metrics["seconds"] = time.perf_counter() - start
            report[split][source] = metrics
            if args.learning_curve and split == "validation" and source == "uit":
                uit = train.index[train.source == "uit"].to_numpy()
                neu = train.index[train.source == "neu"].to_numpy()
                if len(neu) < 10001:
                    raise ValueError("Learning curve needs more than 10000 NEU training examples")
                subsets = {len(neu): neu}
                report["subsample_seed"] = args.seed
                for n in (10000, 5000):
                    splitter = StratifiedShuffleSplit(n_splits=1, train_size=n, random_state=args.seed)
                    pick, _ = next(splitter.split(neu, train.label.iloc[neu]))
                    neu = neu[pick]
                    subsets[n] = neu
                subsets[0] = []
                curve = {}
                for n, ids in sorted(subsets.items()):
                    idx = np.concatenate([uit, np.asarray(ids, dtype=int)])
                    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
                    lr.fit(x[idx], train.label.iloc[idx])
                    score = classification_report(group.label, lr.predict(vectors), labels=[0, 1, 2],
                                                  output_dict=True, zero_division=0)
                    curve[n] = {"macro_f1": score["macro avg"]["f1-score"], "neutral_f1": score["1"]["f1-score"]}
                report["uit_validation_learning_curve"] = curve
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
