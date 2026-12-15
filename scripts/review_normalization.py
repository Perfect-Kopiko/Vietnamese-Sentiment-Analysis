"""Prepare the validation reading sheet and train-only ViLexNorm candidate counts."""

import argparse
import json
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from src.preprocessing import NoiseNormalizer, clean_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", type=Path, default=Path("data/raw/validation.csv"))
    parser.add_argument("--lex-train", type=Path, default=Path(".cache/ViLexNorm/data/train.csv"))
    parser.add_argument("--lex-dev", type=Path, default=Path(".cache/ViLexNorm/data/dev.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/normalization"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    normalizer = NoiseNormalizer()
    df = pd.read_csv(args.validation)
    df.index.name = "validation_row"
    df["cleaned"] = df.text.map(clean_text)
    df["normalized"] = df.cleaned.map(normalizer.normalize)
    changed = df[df.cleaned != df.normalized]
    sample = changed.sample(n=min(50, len(changed)), random_state=42).copy()
    sheet = args.output / "validation_review.csv"
    if not sheet.exists() and len(sample):
        import torch
        from demo.phobert_inference import PhoBERTInference

        torch.set_num_threads(4)
        model = PhoBERTInference("checkpoints/best_phobert/model.pt")
        for name, enabled in [("pred_without_dictionary", False), ("pred_with_dictionary", True)]:
            sample[name] = [int(model.predict_proba(t, enabled).argmax()) for t in sample.text]
        sample["your_observation"] = ""
        sample.to_csv(sheet, encoding="utf-8-sig", mode="x")
    print(f"Validation: {len(changed)}/{len(df)} changed by dictionary, sample {len(sample)}")

    counts = Counter()
    pairs = pd.read_csv(args.lex_train, keep_default_na=False)
    for row in pairs.itertuples():
        before, after = row.original.lower().split(), row.normalized.lower().split()
        for tag, a, b, c, d in SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
            if tag == "replace" and b-a == 1 and 1 <= d-c <= 3:
                counts[(before[a], " ".join(after[c:d]))] += 1
    rows = [(a, b, n, normalizer.teencode_dict.get(a, "")) for (a, b), n in counts.most_common() if n >= 3]
    pd.DataFrame(rows, columns=["original", "candidate", "aligned_count", "current_rule"]).to_csv(
        args.output / "vilexnorm_train_candidates.csv", index=False, encoding="utf-8-sig"
    )
    dev = pd.read_csv(args.lex_dev, keep_default_na=False)
    reference = dev.normalized.str.casefold().str.split()
    before = dev.original.str.casefold().str.split() == reference
    after = dev.original.map(normalizer.normalize).str.casefold().str.split() == reference
    summary = {"dev_pairs": len(dev), "train_pairs": len(pairs),
               "exact_before": int(before.sum()), "exact_after": int(after.sum()),
               "fixed": int((~before & after).sum()), "broken": int((before & ~after).sum())}
    (args.output / "vilexnorm_dev.json").write_text(json.dumps(summary, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
