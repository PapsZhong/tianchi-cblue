"""Test order-invariant inference for the two deployed CHIP-STS classifiers."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from cblue_project.data import load_records, split_path, write_json
from export_ensemble import ensemble_scores
from lead_evaluation import WORK, baseline_file, halves, read


def predict(project, split):
    rows = load_records(
        split_path(project / "data/raw", "sts", split), "sts", require_labels=split == "dev"
    )
    swapped = [dict(row, text1=row["text2"], text2=row["text1"]) for row in rows]
    members = [
        project / "artifacts/macbert/sts/macbert_seed42",
        project / "artifacts/iteration_20261028/seed2026/sts/macbert_seed2026",
    ]
    task, scores = ensemble_scores(members, rows + swapped, "cuda")
    normal, reverse = np.split(scores, 2)
    labels = np.array(task.labels)
    return rows, labels[normal.argmax(axis=1)], labels[(normal + reverse).argmax(axis=1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    project = parser.parse_args().project
    out = project / WORK
    rows, baseline, candidate = predict(project, "dev")
    gold = np.array([row["label"] for row in rows])
    tune, hold = halves([json.dumps(sorted((r["text1"], r["text2"])), ensure_ascii=False) for r in rows])
    groups = {"all": np.arange(len(rows)), "tune": tune, "holdout": hold}
    scores = {
        key: {name: f1_score(gold[ix], values[ix], average="macro") for name, ix in groups.items()}
        for key, values in (("baseline", baseline), ("candidate", candidate))
    }
    prev = read(project / "artifacts/reports/iteration_20261028/sts_dev_selection.json")
    if abs(scores["baseline"]["all"] - prev["candidates"]["equal_ensemble"]["macro_f1"]) > 1e-8:
        raise ValueError("Could not reproduce deployed development baseline")
    delta = {group: scores["candidate"][group] - scores["baseline"][group] for group in groups}
    accepted = delta["all"] >= 0.002 and min(delta["tune"], delta["holdout"]) > 0
    result = {
        **scores,
        "accepted": bool(accepted),
        "total": len(rows),
        "holdout_count": len(hold),
        "corrected": int(((candidate == gold) & (baseline != gold)).sum()),
        "new_errors": int(((candidate != gold) & (baseline == gold)).sum()),
    }
    write_json(out / "sts_metrics.json", result)
    print(result, flush=True)
    if accepted:
        rows, baseline, candidate = predict(project, "test")
        deployed = json.loads(baseline_file(project, "CHIP-STS_test.json"))
        if [r["label"] for r in deployed] != baseline.tolist() or [r["id"] for r in deployed] != [
            r["id"] for r in rows
        ]:
            raise ValueError("Test baseline does not match v14")
        write_json(out / "CHIP-STS_test.json", [dict(r, label=y) for r, y in zip(rows, candidate.tolist())])


if __name__ == "__main__":
    main()
