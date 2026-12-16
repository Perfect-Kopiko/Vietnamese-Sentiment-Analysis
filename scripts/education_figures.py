"""Build report figures from the recorded experiments."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("reports/experiments")
OUT = ROOT / "figures"
COLORS = ["#00786B", "#3660A3", "#D26B38"]
NAMES = {"tfidf-education": "TF-IDF", "gte-education": "GTE", "visobert": "ViSoBERT",
         "qwen-lora": "Qwen3 + LoRA", "mmbert": "mmBERT", "mmbert-topics": "mmBERT + chủ đề",
         "phobert-from-uit": "PhoBERT từ UIT"}


def save(fig, name):
    fig.tight_layout(pad=1)
    fig.savefig(OUT / (name + ".png"), dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def bars(table, title, name):
    fig, ax = plt.subplots(figsize=(10, 5))
    table.mul(100).plot.barh(ax=ax, color=COLORS, width=.77)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", padding=4, fontsize=9)
    ax.set(xlim=(0, 105), ylabel="", xlabel="Macro-F1 (%)")
    ax.set_title(title, loc="left", pad=24, fontsize=15, fontweight="bold")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    ax.spines[:].set_visible(False)
    save(fig, name)


def main():
    OUT.mkdir(exist_ok=True)
    scores = pd.read_csv(ROOT / "test_scores.csv")
    table = scores.pivot(index="run", columns="source", values="macro_f1")
    bars(table.loc[list(NAMES), ["uit", "neu"]].rename(index=NAMES, columns={"uit":"UIT", "neu":"NEU"}),
         "Kết quả trên hai tập test", "models")
    counts = pd.read_csv(ROOT / "eda.csv").query("split == 'train'").set_index("source")
    cols = ["negative", "neutral", "positive"]
    pct = counts[cols].div(counts.rows, axis=0).mul(100)
    pct.index = ["NEU-ESC", "UIT-VSFC"]
    pct.columns = ["Tiêu cực", "Trung tính", "Tích cực"]
    fig, ax = plt.subplots(figsize=(10, 3.5))
    pct.plot.barh(stacked=True, color=["#B54737", "#546478", "#00786B"], ax=ax, width=.64)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", label_type="center", color="white", fontsize=10)
    ax.set(xlim=(0,100), xlabel="Tỷ lệ trong tập train (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(.5,1), ncol=3, frameon=False)
    ax.spines[:].set_visible(False)
    save(fig, "distribution")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for folder, color, seed in zip(["gte-education","gte-seed-7","gte-seed-123"], COLORS, [42,7,123]):
        curve = json.loads((ROOT / folder / "metrics.json").read_text())["uit_validation_learning_curve"]
        ax.plot([int(k) for k in curve], [v["macro_f1"]*100 for v in curve.values()],
                color=color, marker="o", label=f"Seed {seed}")
    ax.set(xticks=[0,5000,10000,22463], ylabel="Macro-F1 validation UIT (%)",
           xlabel="Số câu NEU bổ sung vào 11.426 câu UIT")
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False)
    save(fig, "curve")
    trials = []
    for path in [ROOT / "mmbert-topics", *sorted(ROOT.glob("topics-*"))]:
        data = json.loads((path / "metrics.json").read_text())
        config = data["config"]
        best = data["epochs"][data["best_epoch"]-1]
        trials.append(dict(weight=config.get("topic_weight", .3), seed=config.get("seed", 42),
                           epoch=data["best_epoch"], epochs_run=len(data["epochs"]),
                           uit=best["uit"]["macro avg"]["f1-score"], neu=best["neu"]["macro avg"]["f1-score"]))
    trials = pd.DataFrame(trials)
    trials["mean"] = trials[["uit", "neu"]].mean(axis=1)
    trials.to_csv(ROOT / "topic_validation.csv", index=False)
    audit = ROOT / "audit"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for source, ax in zip(["uit", "neu"], axes):
        matrix = pd.read_csv(audit / f"confusion_{source}.csv").to_numpy()
        ratio = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(ratio, cmap="Blues", vmin=0, vmax=1)
        for i, j in np.ndindex(matrix.shape):
            ax.text(j, i, f"{matrix[i,j]}\n{ratio[i,j]:.1%}", ha="center", va="center",
                    color="white" if ratio[i,j] > .55 else "#173044")
        labels = ["Tiêu cực", "Trung tính", "Tích cực"]
        ax.set(xticks=range(3), yticks=range(3), xticklabels=labels, yticklabels=labels,
               xlabel="Dự đoán", ylabel="Nhãn thật", title=source.upper())
    save(fig, "confusion")


if __name__ == "__main__":
    main()
