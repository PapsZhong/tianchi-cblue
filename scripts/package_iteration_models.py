"""Package new model artifacts as a delta over the immutable four-task v1 release."""
import argparse
import json
from pathlib import Path
import zipfile

from cblue_project.data import sha256, write_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--project", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
root = Path(args.project).resolve()
iteration = root / "artifacts/iteration_20261028"
selected = {}
for task in ("qic", "qtr", "qqr", "sts", "ctc"):
    selection = json.loads((iteration / "selection" / task / "selection.json").read_text())
    selected[task] = str(Path(selection["selected_model_dir"]).relative_to(root))
write_json(iteration / "selected_models.json", selected)
allowed = {"metadata.json", "metrics.json", "history.json", "training_config.json", "data_audit.json", "train.log"}
destination = Path(args.output)
destination.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
    for directory in [iteration / "seed2026", iteration / "ctc_seed42", iteration / "ctc_seed2026",
                      iteration / "ctc_svm", iteration / "selection"]:
        for path in sorted(directory.rglob("*")):
            if path.is_file() and ("checkpoint" in path.parts or path.name in allowed or path.name == "model.joblib"):
                archive.write(path, str(path.relative_to(root)))
    archive.write(iteration / "selected_models.json", str((iteration / "selected_models.json").relative_to(root)))
with zipfile.ZipFile(destination) as archive:
    assert archive.testzip() is None
    assert not any(p.endswith(("dev_predictions.json", "errors.csv")) for p in archive.namelist())
print(json.dumps({"archive": str(destination), "bytes": destination.stat().st_size,
                  "sha256": sha256(destination), "selected_models": selected}, ensure_ascii=False), flush=True)
