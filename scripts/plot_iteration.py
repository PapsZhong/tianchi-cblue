"""Plot recorded dev and official test scores; never infer one from the other."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--reports", default="artifacts/reports/iteration_20261028")
parser.add_argument("--output", default="artifacts/reports/iteration_20261028/iteration_metrics.png")
args = parser.parse_args()
reports = Path(args.reports)
tasks = ["qic", "qtr", "qqr", "sts", "ctc"]
reference, selected = [], []
for task in tasks:
    row = json.loads((reports / f"{task}_dev_selection.json").read_text())
    reference.append(row["candidates"][row["reference"]][row["primary_metric"]] * 100)
    selected.append(row["candidates"][row["selected"]][row["primary_metric"]] * 100)
reference[-1] = json.loads((reports / "ctc_svm_vs_selected.json").read_text())["svm"] * 100
online = json.loads((reports / "online_comparison.json").read_text())["task_changes"]
keys = ["KUAKE-QIC-Acc", "KUAKE-QTR-Acc", "KUAKE-QQR-Acc", "CHIP-STS-F1", "CHIP-CTC-F1"]
fig, axes = plt.subplots(2, 1, figsize=(10, 8), layout="constrained")
for ax, title, first, second in [
    (axes[0], "Development set: model selection", reference, selected),
    (axes[1], "Official hidden test: jobs 50282 vs 50284", [online[k]["baseline"] for k in keys],
     [online[k]["optimized"] for k in keys]),
]:
    x = np.arange(len(tasks))
    for offset, values, color, label in [(-.18, first, "#a0a9b8", "Reference"),
                                       (.18, second, "#247ba0", "Dev-selected ensemble")]:
        bars = ax.bar(x + offset, values, .34, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set(title=title, ylabel="Primary metric (%)", ylim=(0, 100))
    ax.set_xticks(x, ["QIC / Acc", "QTR / Acc", "QQR / Acc", "STS / Macro-F1", "CTC / Macro-F1"])
    ax.grid(axis="y", alpha=.15)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False)
fig.suptitle("CBLUE five-task iteration, 2026-10-28")
fig.supxlabel("Dev CTC reference: SVM; other references: v1 MacBERT. Test CTC: newly added, v1 absent.", fontsize=9)
destination = Path(args.output)
destination.parent.mkdir(exist_ok=True, parents=True)
fig.savefig(destination, dpi=180)
print(destination)
