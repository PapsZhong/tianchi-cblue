"""Share source, models and aggregate results without redistributing corpus text."""
import argparse
import zipfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
destination = Path(args.output).resolve()
destination.parent.mkdir(parents=True, exist_ok=True)
excluded_dirs = {".venv", ".git", ".pytest_cache", "__pycache__", "data", "models"}
allowed_artifact_names = {"model.joblib", "metadata.json", "metrics.json", "data_audit.json", "history.json", "training_config.json", "train.log"}
with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.resolve() == destination:
            continue
        rel = path.relative_to(root)
        if any(part in excluded_dirs or part.endswith(".egg-info") for part in rel.parts):
            continue
        if path.suffix == ".zip":
            continue
        if "artifacts" in rel.parts:
            if "reports" not in rel.parts and "checkpoint" not in rel.parts and path.name not in allowed_artifact_names:
                continue
        archive.write(path, str(Path(root.name) / rel))
print(f"Created {destination} ({destination.stat().st_size / 1024 / 1024:.1f} MiB)")
