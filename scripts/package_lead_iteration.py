"""Build the v15 retrieval or v16 decision-tree submission from its evaluated predecessor."""

import argparse
from copy import copy
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from cblue_project.boost_submission import validate_classification
from cblue_project.data import sha256, write_json
from cblue_project.full_submission import SPECS, validate_remaining
from cblue_project.tasks import get_task
from lead_evaluation import BASE_NAME, BASE_SHA, REPORT, WORK, read


def validate(project, predictions, task, old, tmp):
    data = project / "data/alltasks_20261030"
    if task in ("sts", "qqr", "qtr"):
        name = get_task(task).name + "_test.json"
        check = validate_classification(task, project / "data/raw", predictions / name)
        # The official checker expects a label field in its reference. The raw
        # test input has none. The previously evaluated ZIP supplies these IDs.
        source = tmp / name
        source.write_bytes(old.read(name))
        checker_name = f"format_checker_{task.upper()}.py"
        check["checker_reference_sha256"] = sha256(source)
    else:
        name, _, checker_name, folder = SPECS[task]
        source = data / "raw" / folder / name
        corpus_ids = None
        if task == "ir":
            with (source.parent / "corpus.tsv").open(encoding="utf-8-sig") as stream:
                corpus_ids = {line.split("\t", 1)[0] for line in stream if line.strip()}
        check = validate_remaining(task, source, predictions / name, corpus_ids)
    checker = data / "official_checkers" / checker_name
    proc = subprocess.run(
        [sys.executable, str(checker), str(source), name],
        cwd=predictions,
        capture_output=True,
        text=True,
        timeout=90,
        check=True,
    )
    if "Format Check Success!" not in proc.stdout:
        raise ValueError(f"Official format checker did not confirm {task}")
    return {**check, "checker_sha256": sha256(checker), "official_checker_passed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--tree-beam", action="store_true", help="Build v16 from the evaluated v15 ZIP")
    args = parser.parse_args()
    project = args.project.resolve()
    submissions = project / "submissions"
    predictions = project / WORK
    report_dir = project / REPORT
    v15 = submissions / "cblue3_lead_v15_20261119.zip"
    if args.tree_beam:
        base, base_job = v15, 50354
        base_sha = "e9e58758e516e0c502ddf562469cba34be67a5d672a7963c2573de0275384a00"
        output = submissions / "cblue3_tree_v16_20261119.zip"
        predictions = predictions / "beam"
        report_dir = report_dir.with_name("lead_tree_20261119")
        model = "MacBERT-Qwen3-v16-TreeBeam"
        candidates = ("text2dt",)
    else:
        base, base_job, base_sha = submissions / BASE_NAME, 50353, BASE_SHA
        output = v15
        model = "MacBERT-Qwen3-v15-Lead"
        candidates = ("ir", "causal", "text2dt", "sts")
    if sha256(base) != base_sha:
        raise ValueError("Evaluated base archive hash mismatch")
    checks = []
    with zipfile.ZipFile(base) as old, tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        tmp = Path(scratch)
        if len(old.namelist()) != 18 or len(set(old.namelist())) != 18:
            raise ValueError("Unexpected base archive membership")
        for task in candidates:
            if read(predictions / f"{task}_metrics.json")["accepted"]:
                checks.append(validate(project, predictions, task, old, tmp))
        changed = {row["filename"] for row in checks}
        if not changed or not changed <= set(old.namelist()):
            raise ValueError("Missing validated replacement")
        with zipfile.ZipFile(tmp / output.name, "w") as new:
            for member in old.infolist():
                data = (
                    (predictions / member.filename).read_bytes()
                    if member.filename in changed
                    else old.read(member)
                )
                new.writestr(copy(member), data)
        with zipfile.ZipFile(tmp / output.name) as new:
            if new.testzip() or changed != {
                name for name in old.namelist() if old.read(name) != new.read(name)
            }:
                raise ValueError("Unexpected archive differences")
        (tmp / output.name).replace(output)
    report = {
        "organization": "Haopeng",
        "model": model,
        "base_job": base_job,
        "base_archive_sha256": base_sha,
        "task_ids": list(range(90, 109)),
        "filename": output.name,
        "archive_sha256": sha256(output),
        "changed_files": sorted(changed),
        "identical_files": 18 - len(changed),
        "checks": checks,
    }
    write_json(report_dir / "submission_manifest.json", report)
    print(output.name, sorted(changed))


if __name__ == "__main__":
    main()
