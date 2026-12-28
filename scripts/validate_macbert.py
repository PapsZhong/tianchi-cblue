"""Reload each checkpoint, reproduce full dev predictions, and export all test rows."""
import argparse
import json
from pathlib import Path

from cblue_project.data import load_split, sha256, split_path, write_json
from cblue_project.predict import Predictor, check_submission
from cblue_project.tasks import TASKS
from cblue_project.submission import BASELINE_TASKS

parser = argparse.ArgumentParser()
parser.add_argument("--models", default="artifacts/macbert")
parser.add_argument("--data", default="data/raw")
parser.add_argument("--predictions", default="artifacts/macbert_submissions")
parser.add_argument("--report", default="artifacts/reports/macbert_checkpoint_checks.json")
parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cuda")
parser.add_argument("--tasks", nargs="+", choices=TASKS, default=BASELINE_TASKS)
args = parser.parse_args()
checks = []
for key in args.tasks:
    task = TASKS[key]
    directory = Path(args.models) / key / "macbert_seed42"
    predictor = Predictor(directory, device=args.device)
    dev = load_split(args.data, key, "dev")
    recorded = json.loads((directory / "dev_predictions.json").read_text(encoding="utf-8"))
    actual = [row["label"] for row in predictor.predict(dev)]
    expected = [row["prediction"] for row in recorded]
    if actual != expected:
        raise RuntimeError(f"{key} 重载后的 dev 预测与保存记录不一致")
    raw_path = split_path(args.data, key, "test")
    rows = load_split(args.data, key, "test")
    predictions = predictor.predict(rows)
    output = Path(args.predictions) / raw_path.name
    write_json(output, [dict(row, label=p["label"]) for row, p in zip(rows, predictions)])
    format_check = check_submission(raw_path, output, key)
    checks.append({"task": key, "checkpoint": str(directory / "checkpoint"),
                   "dev_predictions_identical": True, "dev_count": len(dev),
                   "test_count": len(rows), "test_format_check": format_check,
                   "prediction_sha256": sha256(output),
                   "checkpoint_sha256": sha256(directory / "checkpoint" / "model.safetensors")})
    print(f"{key}: dev {len(dev)} identical; test {len(rows)} valid", flush=True)
    del predictor
write_json(args.report, checks)
