"""Pack selected, independently validated task files on top of a scored submission."""

import argparse
from copy import copy
from pathlib import Path
import tempfile
import zipfile

from cblue_project.data import sha256, write_json
from grounded_tree import V17, V17_HASH, WORK
from lead_evaluation import read
from package_lead_iteration import validate

REPORTS = Path("artifacts/reports")
VERSIONS = {
    18: ("grounded_20261120", "MacBERT-Qwen3-v18-Grounded"),
    19: ("grounded_extended_20261120", "MacBERT-Qwen3-v19-Extended"),
    20: ("tree20_20261120", "Haopeng-v20-Text2DT"),
    21: ("grounded_best_20261120", "MacBERT-Qwen3-v21-Fusion"),
}
METHODS = {
    "node": ("text2dt", WORK / "node_metrics.json", WORK / "node"),
    "spans": ("text2dt", WORK / "text2dt_metrics.json", WORK),
    "depth": ("ir", WORK / "ir_depth_metrics.json", WORK),
    "sts": ("sts", WORK / "sts_metrics.json", WORK),
    "qqr": ("qqr", WORK / "qqr_metrics.json", WORK),
    "causal": ("causal", WORK / "causal_metrics.json", WORK),
    "tree20": ("text2dt", REPORTS / "tree20_20261120/validation.json", Path("artifacts/tree20_20261120")),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, choices=VERSIONS, required=True)
    parser.add_argument("--base-version", type=int, default=17)
    parser.add_argument("methods", choices=METHODS, nargs="+")
    args = parser.parse_args()
    if args.base_version >= args.version:
        raise ValueError("Base version must predate the new one")
    report_name, model = VERSIONS[args.version]
    destination = REPORTS / report_name
    response_path = destination / "submission_response.json"
    receipt = read(response_path) if response_path.exists() else None
    if receipt is not None and args.version != 20:
        raise ValueError("Already submitted this version")
    if args.base_version == 17:
        archive, base_hash, job_id = V17, V17_HASH, 50358
    else:
        earlier = REPORTS / VERSIONS[args.base_version][0]
        previous = read(earlier / "submission_manifest.json")
        job = read(earlier / "job_status.json")
        baseline_score = read(REPORTS / "refine_causal_20261120/job_status.json")["total_score"]
        if job["status"] != 3 or float(job["total_score"]) <= float(baseline_score):
            raise ValueError("Base version did not improve v17")
        archive = Path("submissions") / previous["filename"]
        base_hash, job_id = previous["archive_sha256"], job["job_id"]
    if sha256(archive) != base_hash:
        raise ValueError("Official base ZIP hash mismatch")
    suffix = "text2dt" if args.version == 20 else "grounded"
    output = archive.with_name(f"cblue3_v{args.version}_{suffix}_20261120.zip")
    checks = []
    with zipfile.ZipFile(archive) as old, tempfile.TemporaryDirectory(dir=output.parent) as temp:
        scratch = Path(temp).resolve()
        oldnames = old.namelist()
        if len(oldnames) != 18 or len(set(oldnames)) != 18:
            raise ValueError("Wrong archive member count")
        files = {}
        for method in args.methods:
            task, metrics, folder = METHODS[method]
            if not read(metrics)["accepted"]:
                raise ValueError(f"{method} did not pass development validation")
            check = validate(Path.cwd(), folder.resolve(), task, old, scratch)
            name = check["filename"]
            if name in files or name not in oldnames:
                raise ValueError("Duplicate or missing replacement")
            checks.append(check)
            files[name] = (folder / name).read_bytes()
        package = scratch / output.name
        with zipfile.ZipFile(package, "w") as new:
            for member in old.infolist():
                new.writestr(
                    copy(member), files[member.filename] if member.filename in files else old.read(member)
                )
        with zipfile.ZipFile(package) as new:
            if (
                new.testzip()
                or new.namelist() != oldnames
                or {k for k in oldnames if new.read(k) != old.read(k)} != set(files)
            ):
                raise ValueError("Archive differences do not match validated tasks")
        if receipt is not None:
            submitted = read(destination / "submission_manifest.json")
            if (
                submitted["filename"] != output.name
                or submitted["archive_sha256"] != sha256(package)
                or receipt["submission_sha256"] != submitted["archive_sha256"]
            ):
                raise ValueError("Rebuilt ZIP does not match the submitted archive")
            if output.exists() and sha256(output) != submitted["archive_sha256"]:
                raise ValueError("An unrelated local archive already exists at the output path")
            if not output.exists():
                package.replace(output)
            print(f"Verified submitted archive: {output}", flush=True)
            return
        package.replace(output)
    result = {
        "organization": "Haopeng",
        "model": model,
        "base_job": job_id,
        "base_archive_sha256": base_hash,
        "task_ids": list(range(90, 109)),
        "filename": output.name,
        "archive_sha256": sha256(output),
        "changed_files": sorted(files),
        "identical_files": 18 - len(files),
        "methods": args.methods,
        "checks": checks,
    }
    write_json(destination / "submission_manifest.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
