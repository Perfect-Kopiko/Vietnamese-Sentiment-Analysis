"""Build source-tagged official splits with independent topic namespaces."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

from data.download_data import DATASET_NAME, REVISION

NEU = "hung20gg/NEU-ESC"
SPLITS = {"train": "train", "validation": "val", "test": "test"}


def read_neu(path):
    df = pd.read_csv(path, keep_default_na=False)
    df.columns = df.columns.str.strip().str.lower()
    aliases = {"text": ("text", "sentence", "comment"), "label": ("sentiment", "labels", "label"),
               "topic": ("classification", "topic", "topics")}
    for target, choices in aliases.items():
        matches = [name for name in choices if name in df]
        if len(matches) != 1:
            raise ValueError(f"{path}: expected one of {choices}, found {list(df.columns)}")
        df = df.rename(columns={matches[0]: target})
    df = df[["text", "label", "topic"]].copy()
    df.label = pd.to_numeric(df.label, errors="raise")
    if not df.label.isin([0, 1, 2, 3]).all():
        raise ValueError(f"{path}: unexpected NEU sentiment code")
    df = df.loc[df.label != 3].copy()
    df.label = df.label.map({0: 1, 1: 2, 2: 0})
    df.topic = pd.to_numeric(df.topic, errors="raise")
    if not df.topic.isin(range(10)).all():
        raise ValueError(f"{path}: unexpected NEU topic code")
    df.topic = df.topic.astype(int)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--uit-only", action="store_true")
    parser.add_argument("--neu-dir", type=Path)
    parser.add_argument("--neu-revision", default="main")
    args = parser.parse_args()
    out = Path("data/processed") / ("uit" if args.uit_only else "education")
    cache = ".cache/hf/hub"
    revisions = {"uit": REVISION}
    if not args.uit_only and not args.neu_dir:
        revisions["neu"] = HfApi().dataset_info(NEU, revision=args.neu_revision).sha
    splits = {}
    for split, short in SPLITS.items():
        path = hf_hub_download(DATASET_NAME, f"default/{split}/0000.parquet", repo_type="dataset",
                               revision=REVISION, cache_dir=cache)
        uit = pd.read_parquet(path).rename(columns={"sentence": "text", "sentiment": "label"})
        parts = [uit[["text", "label", "topic"]].assign(source="uit")]
        if not args.uit_only:
            name = f"{short}_set.csv"
            path = args.neu_dir / name if args.neu_dir else Path(hf_hub_download(
                NEU, name, repo_type="dataset", revision=revisions["neu"], cache_dir=cache))
            revisions[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            parts.append(read_neu(path).assign(source="neu"))
        df = pd.concat(parts, ignore_index=True)
        df["key"] = df.text.str.normalize("NFC").str.casefold().str.split().str.join(" ")
        if df.key.isna().any() or df.key.eq("").any():
            raise ValueError(f"Missing text in {split}")
        splits[split] = df

    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    counts = {}
    for split in ("test", "validation", "train"):
        df = splits[split]
        keep = ~df.key.isin(seen)
        seen.update(df.key)
        counts[split] = {"removed_cross_split": int((~keep).sum()),
                         "rows": df.loc[keep, "source"].value_counts().to_dict()}
        df.loc[keep].drop(columns="key").to_csv(out / f"{split}.csv", index=False)
    (out / "manifest.json").write_text(json.dumps({"revisions": revisions, "splits": counts}, indent=2))


if __name__ == "__main__":
    main()
