"""Replace one validated prediction file in a previously evaluated CBLUE archive."""

import argparse
from copy import copy
from pathlib import Path
import tempfile
import zipfile

from cblue_project.data import sha256, write_json
from lead_evaluation import read
from package_lead_iteration import validate
from refine_extraction import ARCHIVE, DIGEST, WORK


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["causal", "text2dt"])
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--tree-method", choices=["ensemble", "verifier"], default="ensemble")
    args = parser.parse_args()
    project = args.project.resolve()
    reports = project / "artifacts/reports"
    predictions = project / WORK
    base_name, base_hash, base_job = ARCHIVE, DIGEST, 50355
    if args.task == "causal":
        folder = "refine_causal_20261120"
        version, model = 17, "MacBERT-Qwen3-v17-Causal"
    else:
        folder = "refine_tree_20261120"
        version, model = 18, "MacBERT-Qwen3-v18-Tree"
        predictions = predictions / ("verifier" if args.tree_method == "verifier" else "final")
        causal = reports / "refine_causal_20261120"
        previous = read(causal / "job_status.json")
        v16 = read(reports / "lead_tree_20261119/job_status.json")
        if previous["status"] != 3 or previous["model"] != "MacBERT-Qwen3-v17-Causal":
            raise ValueError("Missing v17 evaluation")
        if float(previous["total_score"]) > float(v16["total_score"]):
            manifest = read(causal / "submission_manifest.json")
            if manifest["archive_sha256"] != read(causal / "submission_response.json")["submission_sha256"]:
                raise ValueError("v17 digest differs from the submitted archive")
            base_name, base_hash, base_job = (
                manifest["filename"],
                manifest["archive_sha256"],
                previous["job_id"],
            )
    if not read(predictions / f"{args.task}_metrics.json")["accepted"]:
        raise ValueError("Required development gate did not pass")
    base = project / "submissions" / base_name
    if sha256(base) != base_hash:
        raise ValueError("Wrong evaluated base ZIP")
    output = base.with_name(f"cblue3_v{version}_{args.task}_20261120.zip")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp, zipfile.ZipFile(base) as old:
        tmp = Path(tmp)
        check = validate(project, predictions, args.task, old, tmp)
        name = check["filename"]
        entries = old.namelist()
        if len(set(entries)) != 18 or len(entries) != 18 or name not in entries:
            raise ValueError("Unexpected CBLUE archive membership")
        with zipfile.ZipFile(tmp / output.name, "w") as dest:
            for entry in old.infolist():
                data = (predictions / name).read_bytes() if entry.filename == name else old.read(entry)
                dest.writestr(copy(entry), data)
        with zipfile.ZipFile(tmp / output.name) as dest:
            if dest.testzip() or [k for k in entries if old.read(k) != dest.read(k)] != [name]:
                raise ValueError("Unexpected differences from the evaluated base")
        (tmp / output.name).replace(output)
    manifest = {
        "organization": "Haopeng",
        "model": model,
        "base_job": base_job,
        "base_archive_sha256": base_hash,
        "task_ids": list(range(90, 109)),
        "filename": output.name,
        "archive_sha256": sha256(output),
        "changed_files": [name],
        "identical_files": 17,
        "checks": [check],
    }
    write_json(reports / folder / "submission_manifest.json", manifest)
    print(output.name, manifest["archive_sha256"], check["count"])


if __name__ == "__main__":
    main()
