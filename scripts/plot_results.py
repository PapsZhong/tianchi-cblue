"""Static exportable figures, generated exclusively from recorded experiment metrics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--artifacts", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
root, output = Path(args.artifacts), Path(args.output)
output.mkdir(parents=True, exist_ok=True)
groups = {}
for path in sorted(root.rglob("metrics.json")):
    metrics = json.loads(path.read_text())
    audit = json.loads((path.parent / "data_audit.json").read_text())
    group = (metrics["task"], metrics["data_origin"],
             audit["splits"]["train"]["sha256"], audit["splits"]["dev"]["sha256"])
    groups.setdefault(group, []).append((path.parent.name, metrics))
if not groups:
    raise SystemExit("No metrics found")
fig, axes = plt.subplots(len(groups), 1, figsize=(10, 3.5 * len(groups)), squeeze=False)
for axis, ((task, origin, _, _), entries) in zip(axes[:, 0], sorted(groups.items())):
    metric = entries[0][1]["primary_metric"]
    names = ["majority"] + [name for name, _ in entries]
    scores = [entries[0][1]["majority_baseline"][metric]] + [m[metric] for _, m in entries]
    axis.barh(names, scores, color=["#a1aab9"] + ["#3575b9"] * len(entries))
    axis.set_xlim(0, 1.1)
    axis.set_title(f"{task.upper()} | dev {metric} | {origin}", fontsize=10)
    for i, score in enumerate(scores):
        axis.text(score + .01, i, f"{score:.4f}", va="center", fontsize=9)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_xlabel("Score (0-1)")
fig.tight_layout()
fig.savefig(output / "model_comparison.png", dpi=180, bbox_inches="tight")
plt.close(fig)

qic_names = ["disease", "test result", "cost", "treatment", "effect", "diagnosis",
             "other", "precaution", "cause", "department", "consequence"]
for index, ((task, origin, _, _), entries) in enumerate(sorted(groups.items())):
    name, metrics = max(entries, key=lambda item: item[1][item[1]["primary_metric"]])
    matrix = np.asarray(metrics["confusion_matrix"], dtype=float)
    normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    labels = qic_names if task == "qic" else metrics["label_order"]
    fig, axis = plt.subplots(figsize=(8, 7) if task == "qic" else (6, 5))
    im = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    axis.set(xticks=range(len(labels)), yticks=range(len(labels)),
             xticklabels=labels, yticklabels=labels, xlabel="Predicted", ylabel="Gold",
             title=f"{task.upper()} dev | {name}\nRow-normalized confusion matrix")
    plt.setp(axis.get_xticklabels(), rotation=55, ha="right")
    for row in range(len(labels)):
        for col in range(len(labels)):
            axis.text(col, row, f"{normalized[row, col]:.2f}", ha="center", va="center",
                      fontsize=7, color="white" if normalized[row, col] > .5 else "black")
    fig.colorbar(im, ax=axis, fraction=.046, pad=.04)
    fig.tight_layout()
    fig.savefig(output / f"{task}_{index}_confusion.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
print(f"Figures saved to {output}")
