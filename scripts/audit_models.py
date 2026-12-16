"""Measure local inference, robustness, paired effects and review thresholds."""
import argparse
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.metrics import confusion_matrix, f1_score

from demo.education import MODELS, Predictor, REPORTS
from src.preprocessing import remove_accents, inject_teencode
from src.preprocessing.context_rules import normalize

DATA = Path("data/processed/education")
OUT = REPORTS / "audit"


def typo(text):
    words = text.split()
    for i, word in enumerate(words):
        if len(word) >= 4 and word.isalpha() and word[1] != word[2]:
            words[i] = word[0] + word[2] + word[1] + word[3:]
            return " ".join(words)
    return text


def benchmark(name, sample, hard):
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    predictor = Predictor(name)
    predictor.predict(["Thầy dạy dễ hiểu."])
    start = time.perf_counter()
    scores, _ = predictor.predict(sample.text.tolist())
    elapsed = time.perf_counter() - start
    assert np.allclose(scores.sum(axis=1), 1, atol=1e-5)
    pred = scores.argmax(1)
    row = dict(model=name, n=len(sample), ms_per_row=1000 * elapsed / len(sample),
               rss_mib=psutil.Process().memory_info().rss / 2**20,
               peak_cuda_mib=torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0,
               device="cpu" if name.startswith("tfidf") else predictor.device,
               saved_mib=sum(p.stat().st_size for p in (REPORTS / name).iterdir()
                             if p.suffix in (".pt", ".joblib")) / 2**20,
               clean=f1_score(sample.label, pred, average="macro"))
    hard_pred = predictor.predict(hard.text.tolist())[0].argmax(1)
    for flag, group in hard.groupby("is_sarcastic"):
        row["sarcasm_acc" if flag else "double_neg_acc"] = np.mean(hard_pred[group.index] == group.sentiment)
    variants = {"accents_removed": sample.text.map(remove_accents),
                "typo": sample.text.map(typo),
                "teencode": [inject_teencode(t, prob=.5, seed=i) for i, t in enumerate(sample.text)]}
    for key, texts in variants.items():
        noisy = predictor.predict(list(texts))[0].argmax(1)
        row[key] = f1_score(sample.label, noisy, average="macro")
        row[key + "_changed"] = int((sample.text != texts).sum())
    return row


def macro(y, pred):
    matrix = np.bincount(3 * y + pred, minlength=9).reshape(3, 3)
    return (2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1)).clip(min=1)).mean()


def paired(labels, first, second):
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(2000):
        idx = rng.integers(len(labels), size=len(labels))
        deltas.append(macro(labels[idx], second[idx]) - macro(labels[idx], first[idx]))
    lo, hi = np.quantile(deltas, [.025, .975])
    return dict(delta=macro(labels, second) - macro(labels, first), lower=lo, upper=hi)


def detailed():
    thresholds, comparisons, ablation = [], [], []
    frames = {s: pd.read_csv(DATA / f"{s}.csv", keep_default_na=False) for s in ("validation", "test")}
    base = Predictor("mmbert")
    plain = base.predict(frames["test"].text.tolist())[0].argmax(1)
    del base
    gc.collect()
    model = Predictor("mmbert-topics")
    for source in ("uit", "neu"):
        val = frames["validation"].query("source == @source")
        test = frames["test"].query("source == @source")
        validation = model.predict(val.text.tolist())[0]
        # Retain approximately 80% of validation predictions automatically.
        threshold = np.quantile(validation.max(1), .2)
        scores, topics = model.predict(test.text.tolist(), source)
        pred = scores.argmax(1)
        labels = test.label.to_numpy()
        accept = scores.max(1) >= threshold
        thresholds.append(dict(source=source, threshold=threshold, coverage=accept.mean(),
                               accuracy=(labels == pred).mean(), accepted_accuracy=(labels[accept] == pred[accept]).mean(),
                               topic_accuracy=(topics == test.topic).mean()))
        comparisons.append(dict(source=source, **paired(labels, plain[test.index], pred)))
        matrix = confusion_matrix(labels, pred, labels=[0, 1, 2])
        pd.DataFrame(matrix).to_csv(OUT / f"confusion_{source}.csv", index=False)
        for mode in ("raw", "dictionary", "expanded", "context"):
            texts = test.text.map(lambda t: normalize(t, mode))
            changed = texts != test.text
            variant = pred.copy()
            if changed.any():
                variant[changed] = model.predict(texts[changed].tolist())[0].argmax(1)
            ablation.append(dict(source=source, mode=mode, changed=changed.sum(),
                                 macro_f1=macro(labels, variant),
                                 fixed=((pred != labels) & (variant == labels)).sum(),
                                 broken=((pred == labels) & (variant != labels)).sum()))
        review = val.assign(prediction=validation.argmax(1), confidence=validation.max(1))
        review[review.prediction != review.label].sort_values("confidence", ascending=False).to_csv(
            DATA / f"errors_{source}.csv", index_label="validation_row")
    for name, rows in [("thresholds", thresholds), ("paired", comparisons), ("ablation", ablation)]:
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--detailed", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    if args.detailed:
        detailed()
        return
    test = pd.read_csv(DATA / "test.csv", keep_default_na=False)
    sample = test.groupby("source").sample(n=64, random_state=42).reset_index(drop=True)
    hard = pd.read_csv("data/resources/sarcasm_test.csv")
    rows = []
    for name in MODELS.values():
        print(name, flush=True)
        gc.collect()
        rows.append(benchmark(name, sample, hard))
        pd.DataFrame(rows).to_csv(OUT / "benchmark.csv", index=False)


if __name__ == "__main__":
    main()
