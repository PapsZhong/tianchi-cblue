"""Aggregate best-run error counts; never writes original dataset text to reports."""
import argparse
import json
from pathlib import Path

from cblue_project.data import write_json
from cblue_project.evaluation import compute_metrics

parser = argparse.ArgumentParser()
parser.add_argument("--artifacts", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
root = Path(args.artifacts)
groups = {}
for path in root.rglob("metrics.json"):
    metrics = json.loads(path.read_text(encoding="utf-8"))
    audit = json.loads((path.parent / "data_audit.json").read_text(encoding="utf-8"))
    key = (metrics["task"], metrics["data_origin"],
           audit["splits"]["train"]["sha256"], audit["splits"]["dev"]["sha256"])
    groups.setdefault(key, []).append((path.parent, metrics))
results = []
for (task, origin, train_sha, dev_sha), runs in sorted(groups.items()):
    directory, metrics = max(runs, key=lambda row: row[1][row[1]["primary_metric"]])
    predictions = json.loads((directory / "dev_predictions.json").read_text(encoding="utf-8"))
    labels, matrix = metrics["label_order"], metrics["confusion_matrix"]
    counts = sorted([(matrix[i][j], labels[i], labels[j])
                     for i in range(len(labels)) for j in range(len(labels)) if i != j], reverse=True)
    result = {
        "task": task, "data_origin": origin, "run": str(directory.relative_to(root)),
        "train_sha256": train_sha, "dev_sha256": dev_sha,
        "selection": "本轮同任务、同训练与开发数据中 dev 主指标最高；不是独立测试结果。",
        "top_confusions": [{"gold": gold, "prediction": pred, "count": count}
                           for count, gold, pred in counts[:5]],
        "errors": sum(r["label"] != r["prediction"] for r in predictions),
    }
    if task == "sts":
        result["by_category"] = {}
        for category in sorted({str(r.get("category", "unknown")) for r in predictions}):
            rows = [r for r in predictions if str(r.get("category", "unknown")) == category]
            scores = compute_metrics(rows, [r["prediction"] for r in rows], task)
            result["by_category"][category] = {"count": len(rows), "accuracy": scores["accuracy"],
                                                "macro_f1": scores["macro_f1"]}
    results.append(result)
write_json(args.output, results)
print(f"Saved aggregate analysis: {args.output}")
