"""Audit recorded metrics and exact text overlap, without publishing source texts."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPORT = Path("reports/experiments")
DATA = Path("data/processed/education")


def check_scores():
    scores = pd.read_csv(REPORT / "test_scores.csv")
    counts = pd.read_csv(REPORT / "eda.csv").query("split == 'test'").set_index("source")
    assert scores.run.nunique() == 7
    for run, rows in scores.groupby("run"):
        assert sorted(rows.source) == ["neu", "uit"]
        details = json.loads((REPORT / run / "metrics.json").read_text())
        if "epochs" in details:
            means = [np.mean([m["macro avg"]["f1-score"] for m in epoch.values()])
                     for epoch in details["epochs"]]
            assert details["best_epoch"] == 1 + np.argmax(means)
        for row in rows.itertuples():
            metrics = details["test"][row.source]
            assert row.samples == metrics["macro avg"]["support"] == counts.loc[row.source, "rows"]
            np.testing.assert_allclose(
                [row.macro_f1, row.neutral_f1, row.accuracy],
                [metrics["macro avg"]["f1-score"], metrics["1"]["f1-score"], metrics["accuracy"]],
                atol=1e-12, rtol=0)
            if run == "mmbert-topics":
                cm = pd.read_csv(REPORT / "audit" / f"confusion_{row.source}.csv").to_numpy()
                assert cm.sum() == row.samples
                f1 = 2 * cm.diagonal() / (cm.sum(0) + cm.sum(1))
                np.testing.assert_allclose([f1.mean(), f1[1]], [row.macro_f1, row.neutral_f1])
    print("Verified 14 test rows, epoch selection and both multitask confusion matrices.")


def text_keys(texts):
    """Use identical overlap criteria for the split audit and filtered evaluation."""
    exact = texts.str.normalize("NFC").str.casefold().str.split().str.join(" ")
    relaxed = exact.str.replace(r"[\W_]+", " ", regex=True).str.strip()
    return exact, relaxed


def check_splits(sensitivity=False):
    sets = {}
    for split in ("train", "validation", "test"):
        df = pd.read_csv(DATA / f"{split}.csv", keep_default_na=False)
        assert set(df.source) == {"uit", "neu"} and set(df.label) == {0, 1, 2}
        key, loose = text_keys(df.text)
        assert key.ne("").all()
        sets[split] = set(key), set(loose) - {""}
    for a, b in itertools.combinations(sets, 2):
        exact = len(sets[a][0] & sets[b][0])
        relaxed = len(sets[a][1] & sets[b][1])
        print(f"{a}/{b}: exact={exact}, punctuation-insensitive={relaxed}")
        assert exact == 0
    if sensitivity:
        from demo.education import Predictor
        from sklearn.metrics import f1_score

        model = Predictor("mmbert-topics")
        test = pd.read_csv(DATA / "test.csv", keep_default_na=False)
        _, keys = text_keys(test.text)
        keep = ~keys.isin(sets["train"][1] | sets["validation"][1])
        rows = []
        for source, group in test.groupby("source"):
            pred = model.predict(group.text.tolist())[0].argmax(1)
            mask = keep.loc[group.index].to_numpy()
            rows.append(dict(source=source, excluded=int((~mask).sum()), retained=int(mask.sum()),
                             original=f1_score(group.label, pred, average="macro"),
                             filtered=f1_score(group.label.to_numpy()[mask], pred[mask], average="macro")))
        pd.DataFrame(rows).to_csv(REPORT / "audit/overlap_sensitivity.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sensitivity", action="store_true")
    args = parser.parse_args()
    check_scores()
    if DATA.is_dir() or args.sensitivity:
        check_splits(args.sensitivity)
    else:
        print("Split audit skipped. Run python -m data.prepare_education to retrieve the source data.")
