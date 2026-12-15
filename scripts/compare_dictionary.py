"""Compare dictionary variants at inference with a fixed education TF-IDF model."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import f1_score

from src.preprocessing import NoiseNormalizer, clean_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dictionary", type=Path, default=Path("data/resources/teencode_dict.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/normalization/tfidf_validation.csv"))
    args = parser.parse_args()
    folder = Path("reports/experiments/tfidf-education")
    features = joblib.load(folder / "features.joblib")
    classifier = joblib.load(folder / "classifier.joblib")
    rules = NoiseNormalizer(args.dictionary)
    if not rules.teencode_dict:
        raise ValueError("Expected a nonempty dictionary")
    validation = pd.read_csv("data/processed/education/validation.csv", keep_default_na=False)
    summary = []
    cases = []
    for source, frame in validation.groupby("source"):
        labels = frame.label.to_numpy()
        cleaned = frame.text.map(clean_text)
        changed = (cleaned != cleaned.map(rules.normalize)).to_numpy()
        before = classifier.predict(features.transform(frame.text))
        preprocessor = features["preprocess"]
        preprocessor.mapping_ = rules.teencode_dict
        preprocessor.pattern_ = rules.compiled_regex
        preprocessor.normalize_noise = True
        after = classifier.predict(features.transform(frame.text))
        preprocessor.normalize_noise = False
        review = frame.assign(cleaned=cleaned, normalized=cleaned.map(rules.normalize),
                              pred_before=before, pred_after=after, your_observation="")
        cases.append(review.loc[before != after])
        summary.append({
            "source": source, "rows": len(frame), "changed": int(changed.sum()),
            "prediction_changed": int((before != after).sum()),
            "fixed": int(((before != labels) & (after == labels)).sum()),
            "broken": int(((before == labels) & (after != labels)).sum()),
            "macro_before": f1_score(labels, before, average="macro"),
            "macro_after": f1_score(labels, after, average="macro"),
        })
    args.output.parent.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(summary).to_csv(args.output, index=False)
    review_path = Path("data/processed") / f"{args.output.stem}_changes.csv"
    if not review_path.exists():
        pd.concat(cases).to_csv(review_path, index_label="validation_row", mode="x", encoding="utf-8-sig")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
