"""Reload dev-selected models, verify their predictions, then export unlabeled test rows."""
import argparse
import json
from pathlib import Path

from cblue_project.data import load_split, sha256, split_path, write_json
from cblue_project.predict import Predictor, check_submission
from cblue_project.submission import BASELINE_TASKS
from cblue_project.tasks import TASKS

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", required=True)
parser.add_argument("--selection-root", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--report", required=True)
parser.add_argument("--tasks", nargs="+", choices=TASKS, default=[*BASELINE_TASKS, "ctc"])
parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cuda")
args = parser.parse_args()
checks = []
for task in args.tasks:
    selected = json.loads((Path(args.selection_root) / task / "selection.json").read_text())
    directory = Path(selected["selected_model_dir"])
    members = selected["candidates"][selected["selected"]]["members"]
    for name in members:
        candidate = selected["candidates"][name]
        fingerprint = candidate["fingerprint"]
        if (sha256(Path(candidate["directory"]) / "checkpoint/model.safetensors") != fingerprint["weights_sha256"]
                or sha256(split_path(args.data, task, "dev")) != fingerprint["dev_sha256"]):
            raise ValueError("选择之后模型或开发数据发生变化")
    model = Predictor(directory, args.device)
    dev = load_split(args.data, task, "dev")
    recorded = json.loads((directory / "dev_predictions.json").read_text())
    actual = [r["label"] for r in model.predict(dev)]
    if recorded != [dict(r, prediction=p) for r, p in zip(dev, actual)]:
        raise ValueError("重载后的逐条开发预测与选定模型记录不一致")
    test = load_split(args.data, task, "test")
    predictions = model.predict(test)
    source = split_path(args.data, task, "test")
    destination = Path(args.output) / source.name
    if destination.exists():
        raise ValueError("预测文件已存在；请保留旧版并使用新目录")
    write_json(destination, [dict(r, label=p["label"]) for r, p in zip(test, predictions)])
    checked = check_submission(source, destination, task)
    checks.append({"task": task, "model_dir": str(directory), "selected": selected["selected"],
                   "dev_count": len(dev), "dev_predictions_identical": True, "test_count": len(test),
                   "prediction_sha256": sha256(destination), "raw_sha256": sha256(source),
                   "format_check": checked})
    print(task, selected["selected"], "dev identical", len(dev), "test valid", len(test), flush=True)
    del model
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
write_json(args.report, checks)
