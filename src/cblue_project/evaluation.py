import csv
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .data import write_json
from .tasks import get_task


def compute_metrics(records, predictions, task_key):
    if len(records) != len(predictions) or not records:
        raise ValueError("预测数量必须与非空评估集相同")
    task = get_task(task_key)
    labels = [r["label"] for r in records]
    if any(p not in task.labels for p in predictions):
        raise ValueError("预测中出现未知标签")
    # Fixed label universe avoids accidentally inflating macro F1 on small subsets.
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=list(task.labels), average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, predictions, labels=list(task.labels), average="weighted", zero_division=0)),
        "primary_metric": task.metric,
        "per_class": classification_report(labels, predictions, labels=list(task.labels),
                                             output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=list(task.labels)).tolist(),
        "label_order": list(task.labels),
    }


def environment_info():
    return {"python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__, "sklearn": sklearn.__version__}


def save_evaluation(output, records, predictions, task_key, audit, config, train_labels,
                    train_seconds, predict_seconds):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metrics = compute_metrics(records, predictions, task_key)
    majority = Counter(train_labels).most_common(1)[0][0]
    metrics["majority_baseline"] = {
        "label": majority,
        **{k: v for k, v in compute_metrics(records, [majority] * len(records), task_key).items()
           if k in ("accuracy", "macro_f1")},
    }
    metrics.update({
        "task": task_key, "data_origin": audit["data_origin"],
        "evaluation_split": "dev", "evaluation_count": len(records),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_seconds": train_seconds, "prediction_seconds": predict_seconds,
        "batch_average_ms_per_sample": predict_seconds * 1000 / len(records),
        "latency_note": "批量预测总耗时/样本数；不等于单请求接口延迟，且不含模型加载。",
        "config": config, "environment": environment_info(),
    })
    write_json(output / "metrics.json", metrics)
    write_json(output / "data_audit.json", audit)
    write_json(output / "dev_predictions.json", [dict(r, prediction=p) for r, p in zip(records, predictions)])
    fields = ["id", *get_task(task_key).fields, "label", "prediction"]
    with (output / "errors.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row, pred in zip(records, predictions):
            if row["label"] != pred:
                # Avoid spreadsheet formula evaluation of arbitrary dataset text.
                safe = {k: ("'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v)
                        for k, v in dict(row, prediction=pred).items()}
                writer.writerow(safe)
    return metrics
