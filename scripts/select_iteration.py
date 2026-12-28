"""Select a single model or equal-probability ensemble using dev labels only.

Example: --candidate baseline=/path/seed42 --candidate seed2026=/path/seed2026
The first candidate is the reference. Test labels/scores are never read here.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import time

import numpy as np

from cblue_project.comparison import bootstrap_difference
from cblue_project.data import audit_dataset, load_split, sha256, split_path, text_key, write_json
from cblue_project.evaluation import compute_metrics, save_evaluation
from cblue_project.predict import Predictor
from cblue_project.tasks import TASKS


def select(args):
    task = TASKS[args.task]
    output = Path(args.output).resolve()
    if (output / "selection.json").exists():
        raise ValueError("选择记录已存在；请使用新目录以保留实验历史")
    rows = load_split(args.data, args.task, "dev")
    audit = audit_dataset(args.data, args.task)
    candidates, directories, probabilities, seconds = {}, {}, {}, {}
    for specification in args.candidate:
        name, directory = specification.split("=", 1)
        if not name or name in candidates or name == "equal_ensemble":
            raise ValueError("候选名称必须唯一，且不能为 equal_ensemble")
        directory = Path(directory).resolve()
        metadata = json.loads((directory / "metadata.json").read_text())
        trained_audit = json.loads((directory / "data_audit.json").read_text())
        if metadata["task"] != args.task or metadata["model_type"] != "transformer":
            raise ValueError("只能比较相同任务的 transformer 候选")
        for split in ("train", "dev"):
            if trained_audit["splits"][split]["sha256"] != audit["splits"][split]["sha256"]:
                raise ValueError("候选模型的训练或开发数据指纹不同")
        fingerprint = {
            "dev_sha256": sha256(split_path(args.data, args.task, "dev")),
            "weights_sha256": sha256(directory / "checkpoint" / "model.safetensors"),
            "metadata_sha256": sha256(directory / "metadata.json"),
            "labels": list(task.labels),
        }
        start = time.perf_counter()
        predictor = Predictor(directory, args.device)
        scores = predictor.predict(rows)
        probs = np.asarray([[r["scores"][label] for label in task.labels] for r in scores])
        seconds[name] = time.perf_counter() - start
        del predictor
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        predictions = [task.labels[i] for i in probs.argmax(axis=1)]
        saved = json.loads((directory / "dev_predictions.json").read_text())
        if saved != [dict(r, prediction=p) for r, p in zip(rows, predictions)]:
            raise ValueError("重新加载的逐条开发预测与训练保存记录不一致")
        metrics = compute_metrics(rows, predictions, args.task)
        recorded = json.loads((directory / "metrics.json").read_text())
        if not np.isclose(metrics[task.metric], recorded[task.metric], rtol=0, atol=1e-12):
            raise ValueError("重新计算的主指标与训练记录不一致")
        probabilities[name], directories[name] = probs, directory
        candidates[name] = {"directory": str(directory), "fingerprint": fingerprint,
                            "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                            "members": [name]}
        print(name, metrics[task.metric], flush=True)
    if len(probabilities) > 1:
        probabilities["equal_ensemble"] = np.mean(list(probabilities.values()), axis=0)
        ensemble_predictions = [task.labels[i] for i in probabilities["equal_ensemble"].argmax(axis=1)]
        metrics = compute_metrics(rows, ensemble_predictions, args.task)
        candidates["equal_ensemble"] = {
            "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
            "members": list(directories),
        }
        print("equal_ensemble", metrics[task.metric], flush=True)
    # Stable insertion order breaks ties in favor of the first, simpler single model.
    selected = max(candidates, key=lambda n: candidates[n][task.metric])
    chosen_probs = probabilities[selected]
    chosen = [task.labels[i] for i in chosen_probs.argmax(axis=1)]
    reference = next(iter(candidates))
    baseline = [task.labels[i] for i in probabilities[reference].argmax(axis=1)]
    train = load_split(args.data, args.task, "train")
    train_keys = {text_key(r, args.task) for r in train}
    keep = [i for i, row in enumerate(rows) if text_key(row, args.task) not in train_keys]
    clean = [rows[i] for i in keep]
    clean_scores = {name: compute_metrics(clean, [task.labels[i] for i in probs[keep].argmax(axis=1)],
                                          args.task)[task.metric]
                    for name, probs in probabilities.items()}
    if selected == "equal_ensemble":
        selected_dir = output / "model"
        config = {"model_type": "probability_ensemble", "selection_split": "dev",
                  "selection_metric": task.metric, "weights": "equal", "members": list(directories)}
        save_evaluation(selected_dir, rows, chosen, args.task, audit, config,
                        [r["label"] for r in train], 0, sum(seconds.values()))
        write_json(selected_dir / "metadata.json", {
            "task": args.task, "model_type": "probability_ensemble", "config": config,
            "members": [{"path": os.path.relpath(d, selected_dir), "weight": 1.0}
                        for d in directories.values()],
            "labels": list(task.labels), "data_origin": audit["data_origin"],
            "score_type": "uncalibrated_mean_softmax_probability",
        })
    else:
        selected_dir = directories[selected]
    report = {
        "task": args.task, "primary_metric": task.metric, "selection_split": "dev",
        "selection_rule": "max dev primary metric over named singles and their equal-weight ensemble",
        "candidates": candidates, "reference": reference, "selected": selected,
        "selected_model_dir": str(selected_dir), "dev_count": len(rows),
        "delta": candidates[selected][task.metric] - candidates[reference][task.metric],
        "bootstrap_delta_95ci": bootstrap_difference([r["label"] for r in rows], baseline, chosen,
                                                      task.metric, task.labels),
        "corrected_errors": sum(a != r["label"] and b == r["label"] for r, a, b in zip(rows, baseline, chosen)),
        "new_errors": sum(a == r["label"] and b != r["label"] for r, a, b in zip(rows, baseline, chosen)),
        "without_train_text_overlap": {"removed": len(rows) - len(keep), "remaining": len(keep),
                                        "candidate_scores": clean_scores},
        "note": "仅在 dev 选模型；区间未校正模型选择偏差，也未覆盖训练随机性。未使用隐藏测试标签或线上分数选择参数。",
    }
    write_json(output / "selection.json", report)
    print("selected", selected, selected_dir, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--candidate", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    select(parser.parse_args())
