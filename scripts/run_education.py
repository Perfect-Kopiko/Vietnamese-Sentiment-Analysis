"""Run the local GPU experiments sequentially, reusing completed runs."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path("reports/experiments")


def run(name, model, options, *, retrain=False):
    folder = ROOT / name
    metrics = folder / "metrics.json"
    checkpoint = folder / "best.pt"
    complete = False
    if not retrain and checkpoint.is_file() and checkpoint.stat().st_size and metrics.is_file():
        try:
            result = json.loads(metrics.read_text(encoding="utf8"))
            complete = set(result.get("test", {})) == {"uit", "neu"}
        except json.JSONDecodeError:
            print(f"Incomplete metrics for {name}, restarting training.", flush=True)
    if not complete:
        folder.mkdir(exist_ok=True, parents=True)
        command = [sys.executable, "-u", "-m", "scripts.train_education", model,
                   "--test", "--output", str(folder), *options]
        print(" ".join(command), flush=True)
        with (folder / "training.log").open("a", encoding="utf8") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads(metrics.read_text(encoding="utf8"))
    validation = result["epochs"][result["best_epoch"] - 1]
    return sum(group["macro avg"]["f1-score"] for group in validation.values()) / len(validation)


def summarize():
    rows = []
    for path in sorted(ROOT.glob("*/metrics.json")):
        data = json.loads(path.read_text())
        for source, report in data.get("test", {}).items():
            rows.append([path.parent.name, source, report["macro avg"]["f1-score"],
                         report["1"]["f1-score"], report["accuracy"], report["macro avg"]["support"]])
    with (ROOT / "test_scores.csv").open("w", newline="", encoding="utf8") as output:
        writer = csv.writer(output)
        writer.writerow(["run", "source", "macro_f1", "neutral_f1", "accuracy", "samples"])
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true", help="Replace completed runs with fresh training")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required for the local batch. Use train_education for CPU runs.")
    encoders = {
        "visobert": ["--backbone", ".cache/visobert", "--batch-size", "32"],
        "mmbert": ["--backbone", ".cache/mmBERT-base", "--batch-size", "16", "--freeze-embeddings"],
    }
    scores = {}
    for model, options in encoders.items():
        scores[model] = run(model, model, options, retrain=args.retrain)
        summarize()
    winner = max(scores, key=scores.get)
    run(winner + "-topics", winner, [*encoders[winner], "--multitask"], retrain=args.retrain)
    summarize()
    run("phobert-from-uit", "phobert", ["--resume-uit", "checkpoints/best_phobert/model.pt",
                                        "--batch-size", "16", "--lr", "1e-5"], retrain=args.retrain)
    summarize()
    run("qwen-lora", "qwen", ["--backbone", ".cache/Qwen3-1.7B", "--batch-size", "4", "--epochs", "1"],
        retrain=args.retrain)
    summarize()


if __name__ == "__main__":
    main()
