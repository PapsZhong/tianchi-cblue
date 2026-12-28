"""Export primary-score comparison and epoch curves from actual saved results."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--comparison", default="artifacts/reports/macbert_comparison.json")
parser.add_argument("--output", default="artifacts/reports/figures")
args = parser.parse_args()
rows = json.loads(Path(args.comparison).read_text(encoding="utf-8"))
output = Path(args.output)
output.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for axis, row in zip(axes.flat, rows):
    metric = row["primary_metric"]
    scores = [row["baseline"][metric], row["macbert"][metric]]
    axis.bar(["Best SVM", "MacBERT"], scores, color=["#3575b9", "#e28b36"], width=.55)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel(metric.replace("_", " "))
    axis.set_title(f"{row['task'].upper()} | dev | delta {row['delta'] * 100:+.2f} pp")
    axis.spines[["top", "right"]].set_visible(False)
    for i, score in enumerate(scores):
        axis.text(i, score + .015, f"{score * 100:.2f}%", ha="center", fontsize=10)
fig.suptitle("Same train/dev fingerprints | full-data fine tuning | seed 42", fontsize=11)
fig.tight_layout()
fig.savefig(output / "macbert_vs_svm.png", dpi=180, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for axis, row in zip(axes.flat, rows):
    directory = Path(row["macbert_run"])
    history = json.loads((directory / "history.json").read_text(encoding="utf-8"))
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    epochs = [r["epoch"] for r in history]
    scores = [r["dev_score"] for r in history]
    axis.plot(epochs, scores, "o-", color="#3575b9", label="Dev primary metric")
    best = metrics["config"]["best_epoch"]
    axis.scatter([best], [scores[epochs.index(best)]], color="#e28b36", s=70, zorder=3,
                 label="Selected checkpoint")
    axis.set_xticks(epochs)
    axis.set_xlabel("Epoch")
    axis.set_ylabel(row["primary_metric"].replace("_", " "))
    axis.set_title(row["task"].upper())
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(fontsize=8)
fig.suptitle("Recorded validation curves; checkpoint selected on dev", fontsize=11)
fig.tight_layout()
fig.savefig(output / "macbert_learning_curves.png", dpi=180, bbox_inches="tight")
plt.close(fig)
print(f"Saved MacBERT figures: {output}")
