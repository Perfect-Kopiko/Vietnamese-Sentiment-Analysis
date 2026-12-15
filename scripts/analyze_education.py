"""Education EDA and independent cross-source baselines."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.models.tfidf_baseline import build_pipeline
from src.preprocessing.context_rules import normalize

DATA = Path("data/processed/education")
OUT = Path("reports/experiments")


def main():
    frames = {split: pd.read_csv(DATA / f"{split}.csv", keep_default_na=False)
              for split in ("train", "validation", "test")}
    eda = []
    for split, frame in frames.items():
        for source, group in frame.groupby("source"):
            sizes = group.text.str.split().str.len()
            eda.append(dict(split=split, source=source, rows=len(group),
                            negative=sum(group.label == 0), neutral=sum(group.label == 1),
                            positive=sum(group.label == 2), duplicate_rows=group.text.duplicated().sum(),
                            median_words=sizes.median(), p95_words=sizes.quantile(.95),
                            dictionary_changes=sum(group.text.map(lambda t: normalize(t, "dictionary")) != group.text)))
    pd.DataFrame(eda).to_csv(OUT / "eda.csv", index=False)
    config = json.loads(Path("reports/tfidf/selection.json").read_text())["config"]
    results = []
    for source, group in frames["train"].groupby("source"):
        model = build_pipeline(config, use_segment=True)
        model.fit(group.text, group.label)
        for target, test in frames["test"].groupby("source"):
            pred = model.predict(test.text)
            results.append(dict(train=source, test=target, n=len(test),
                                macro_f1=f1_score(test.label, pred, average="macro")))
    pd.DataFrame(results).to_csv(OUT / "cross_domain.csv", index=False)
    folder = OUT / "tfidf-education"
    features = joblib.load(folder / "features.joblib")
    classifier = joblib.load(folder / "classifier.joblib")
    results = []
    for source, group in frames["validation"].groupby("source"):
        for mode in ("raw", "dictionary", "expanded", "context"):
            texts = group.text.map(lambda t: normalize(t, mode))
            pred = classifier.predict(features.transform(texts))
            correct = pred == group.label.to_numpy()
            if mode == "raw":
                reference = correct
            results.append(dict(source=source, mode=mode, changed=sum(texts != group.text),
                                fixed=np.sum(correct & ~reference), broken=np.sum(~correct & reference),
                                macro_f1=f1_score(group.label, pred, average="macro")))
    pd.DataFrame(results).to_csv(OUT / "normalization.csv", index=False)


if __name__ == "__main__":
    main()
