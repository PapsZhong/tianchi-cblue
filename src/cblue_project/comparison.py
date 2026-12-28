"""Paired, fingerprint-checked comparisons of saved predictions on the same dev set."""
import json
from pathlib import Path

import numpy as np

from .data import load_split, sha256, split_path, text_key, write_json
from .evaluation import compute_metrics
from .tasks import TASKS


def bootstrap_difference(gold, baseline, candidate, metric, labels, samples=1000, seed=2026):
    if samples < 1 or not gold:
        raise ValueError("需要非空评估集和正数 bootstrap 次数")
    indices = {label: i for i, label in enumerate(labels)}
    gold = np.asarray([indices[x] for x in gold])
    baseline = np.asarray([indices[x] for x in baseline])
    candidate = np.asarray([indices[x] for x in candidate])
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(samples):
        selection = rng.integers(0, len(gold), size=len(gold))
        actual = gold[selection]
        scores = []
        for predicted in (baseline[selection], candidate[selection]):
            if metric == "accuracy":
                score = float(np.mean(actual == predicted))
            else:
                f1 = []
                for label in range(len(labels)):
                    tp = np.sum((actual == label) & (predicted == label))
                    denominator = np.sum(actual == label) + np.sum(predicted == label)
                    f1.append(2 * tp / denominator if denominator else 0.0)
                score = float(np.mean(f1))
            scores.append(score)
        differences.append(scores[1] - scores[0])
    lower, upper = np.quantile(differences, [.025, .975])
    return {"samples": samples, "seed": seed, "lower": float(lower), "upper": float(upper),
            "note": "同一 dev 样本的成对重采样区间；不包含训练随机性，也未校正 dev 模型选择偏差。"}


def best_runs(root, model_type):
    runs = {}
    for path in Path(root).rglob("metrics.json"):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if metrics["config"]["model_type"] != model_type:
            continue
        task = metrics["task"]
        if task not in runs or metrics[metrics["primary_metric"]] > runs[task][1][metrics["primary_metric"]]:
            runs[task] = (path.parent, metrics)
    return runs


def compare_models(baselines, candidates, output, data_root=None, bootstrap_samples=1000,
                   tasks=("qic", "qtr", "qqr", "sts")):
    baseline_runs = best_runs(baselines, "tfidf_linear_svm")
    neural_runs = best_runs(candidates, "transformer")
    output = Path(output)
    comparisons = []
    for task_key in tasks:
        task = TASKS[task_key]
        if task_key not in baseline_runs or task_key not in neural_runs:
            raise ValueError(f"缺少 {task_key} 的完整对照实验")
        baseline_dir, baseline_metrics = baseline_runs[task_key]
        neural_dir, neural_metrics = neural_runs[task_key]
        audits = [json.loads((directory / "data_audit.json").read_text())
                  for directory in (baseline_dir, neural_dir)]
        for split in ("train", "dev"):
            if audits[0]["splits"][split]["sha256"] != audits[1]["splits"][split]["sha256"]:
                raise ValueError(f"{task_key} {split} 数据指纹不同，不能成对比较")
        if baseline_metrics["data_origin"] != neural_metrics["data_origin"]:
            raise ValueError("数据来源标记不同")
        saved = [json.loads((directory / "dev_predictions.json").read_text(encoding="utf-8"))
                 for directory in (baseline_dir, neural_dir)]
        if [{k: v for k, v in row.items() if k != "prediction"} for row in saved[0]] != [
                {k: v for k, v in row.items() if k != "prediction"} for row in saved[1]]:
            raise ValueError("开发集 ID、文本、标签或顺序不一致")
        gold = [r["label"] for r in saved[0]]
        predictions = [[r["prediction"] for r in rows] for rows in saved]
        computed = [compute_metrics(saved[0], p, task_key) for p in predictions]
        for recorded, recomputed in zip((baseline_metrics, neural_metrics), computed):
            for metric in ("accuracy", "macro_f1"):
                if not np.isclose(recorded[metric], recomputed[metric], rtol=0, atol=1e-12):
                    raise ValueError("已保存指标与逐条预测不一致")
        correct = [np.asarray(p) == np.asarray(gold) for p in predictions]
        result = {
            "task": task_key, "primary_metric": task.metric,
            "baseline_run": str(baseline_dir), "macbert_run": str(neural_dir),
            "data_origin": baseline_metrics["data_origin"],
            "train_sha256": audits[0]["splits"]["train"]["sha256"],
            "dev_sha256": audits[0]["splits"]["dev"]["sha256"],
            "dev_count": len(gold), "baseline": {k: computed[0][k] for k in ("accuracy", "macro_f1")},
            "macbert": {k: computed[1][k] for k in ("accuracy", "macro_f1")},
            "delta": computed[1][task.metric] - computed[0][task.metric],
            "corrected_errors": int(np.sum(~correct[0] & correct[1])),
            "new_errors": int(np.sum(correct[0] & ~correct[1])),
            "bootstrap_delta_95ci": bootstrap_difference(gold, *predictions, task.metric, task.labels,
                                                           samples=bootstrap_samples),
        }
        if data_root:
            for split in ("train", "dev"):
                if sha256(split_path(data_root, task_key, split)) != result[f"{split}_sha256"]:
                    raise ValueError("敏感性分析的数据文件与实验指纹不一致")
            train_keys = {text_key(r, task_key) for r in load_split(data_root, task_key, "train")}
            keep = [i for i, r in enumerate(saved[0]) if text_key(r, task_key) not in train_keys]
            if not keep:
                raise ValueError("去除重合文本后没有评估样本")
            clean = [saved[0][i] for i in keep]
            clean_scores = [compute_metrics(clean, [p[i] for i in keep], task_key) for p in predictions]
            result["without_train_text_overlap"] = {
                "removed": len(gold) - len(keep), "remaining": len(keep),
                "baseline": clean_scores[0][task.metric], "macbert": clean_scores[1][task.metric],
                "delta": clean_scores[1][task.metric] - clean_scores[0][task.metric],
            }
        comparisons.append(result)
    write_json(output / "macbert_comparison.json", comparisons)
    lines = ["# MacBERT 与现有 SVM 对比", "",
             "使用相同训练与开发数据 SHA256，重新从逐条预测计算指标。下表均为开发集结果。", "",
             "| 任务 | 主指标 | 最佳 SVM | MacBERT | 提升（百分点） | 成对 bootstrap 95% 区间（百分点） |",
             "|---|---|---:|---:|---:|---|" ]
    for row in comparisons:
        interval = row["bootstrap_delta_95ci"]
        lines.append(f"| {row['task'].upper()} | {row['primary_metric']} | "
                     f"{row['baseline'][row['primary_metric']]*100:.2f}% | "
                     f"{row['macbert'][row['primary_metric']]*100:.2f}% | {row['delta']*100:+.2f} | "
                     f"[{interval['lower']*100:+.2f}, {interval['upper']*100:+.2f}] |")
    lines += ["", "bootstrap 区间只描述当前 dev 样本的不确定性；未覆盖训练随机性或模型选择偏差。",
              "SVM 在 CPU 上训练，MacBERT 在 GPU 上训练，训练耗时不能据此作为同硬件速度对比。", ""]
    (output / "macbert_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    return comparisons
