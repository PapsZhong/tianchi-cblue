"""Package validated changes against the scored parent submission using Tianchi’s checkers."""

import argparse
import json
import subprocess
import sys
import zipfile
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

from package_lead_iteration import validate as validate_task

from cblue_project.data import sha256, write_json
from cblue_project.expanded_submission import EXPANDED_TASKS, validate_expansion

WORK = Path("artifacts/rank21_20261125")
REPORT = Path("artifacts/reports/rank21_20261125")
PREV = Path("artifacts/reports/tree20_20261120/submission_manifest.json")
DATA = Path("data/top10_official_20261030")
ARCHIVES = Path("data/top10_20261029/tianchi_official_archives")
CHECKERS = {
    "cdn": "format_checker_CDN.py",
    "qtr": "format_checker_QTR.py",
    "mrg": "format_checker_IMCS_V2_MRG.py",
    "sr": "format_checker_IMCS_V2_SR.py",
}


def package(version=21):
    if version == 21:
        work, report, previous_manifest = WORK, REPORT, PREV
        checkers, parent_job, model = CHECKERS, 50362, "Haopeng-v21-CDN-IMCS"
        filename = "cblue3_v21_cdn_imcs_20261125.zip"
    elif version == 22:
        work, report = (
            Path("artifacts/rank22_20261125"),
            Path("artifacts/reports/rank22_20261125"),
        )
        previous_manifest = REPORT / "submission_manifest.json"
        parent = json.loads((REPORT / "job_status.json").read_text())
        if parent["status"] != 3 or parent["model"] != "Haopeng-v21-CDN-IMCS":
            raise ValueError("v21 evaluation is incomplete")
        checkers, parent_job, model = (
            {"cdn": CHECKERS["cdn"]},
            parent["job_id"],
            "Haopeng-v22-CDN",
        )
        filename = "cblue3_v22_cdn_20261125.zip"
    else:
        raise ValueError("Unknown version")
    previous = json.loads(previous_manifest.read_text())
    base = Path("submissions") / previous["filename"]
    if sha256(base) != previous["archive_sha256"]:
        raise ValueError("Evaluated base ZIP fingerprint mismatch")
    entries = {}
    checks = []
    output = base.with_name(filename)
    with TemporaryDirectory(dir=output.parent) as tmp, zipfile.ZipFile(base) as old:
        names = old.namelist()
        if len(set(names)) != len(names) or len(names) != 18:
            raise ValueError("Unexpected parent submission members")
        for task, checker_name in checkers.items():
            evidence_name = "metrics.json" if version == 22 else f"{task}_metrics.json"
            evidence = json.loads((report / evidence_name).read_text())
            if not evidence["accepted"]:
                continue
            if task == "qtr":
                details = validate_task(
                    Path.cwd(), work.resolve(), task, old, Path(tmp).resolve()
                )
                name = details["filename"]
                entries[name] = (work / name).read_bytes()
                checks.append(details)
                continue
            name, _ = EXPANDED_TASKS[task]
            pred = work / name
            details = validate_expansion(task, pred, DATA)
            prefix = name.removesuffix("_test.json")
            with zipfile.ZipFile(ARCHIVES / (prefix + ".zip")) as src:
                candidates = [
                    m
                    for m in src.namelist()
                    if Path(m).name == name and not m.startswith("__MACOSX")
                ]
                if len(candidates) != 1:
                    raise ValueError("Official archive must contain one test template")
                source = Path(tmp, name)
                source.write_bytes(src.read(candidates[0]))
            checker = DATA / "official_checkers" / checker_name
            run = subprocess.run(
                [sys.executable, str(checker.resolve()), str(source.resolve()), name],
                cwd=work,
                text=True,
                capture_output=True,
                check=True,
            )
            if "Format Check Success!" not in run.stdout:
                raise ValueError(f"{task} checker did not confirm")
            checks.append(
                dict(
                    details,
                    official_checker_passed=True,
                    checker_sha256=sha256(checker),
                )
            )
            entries[name] = pred.read_bytes()
        if not entries:
            raise ValueError("No validated predictions")
        archive = Path(tmp, output.name)
        with zipfile.ZipFile(archive, "w") as z:
            for m in old.infolist():
                z.writestr(
                    copy(m),
                    entries[m.filename] if m.filename in entries else old.read(m),
                )
        with zipfile.ZipFile(archive) as new:
            if (
                new.testzip()
                or new.namelist() != names
                or set(entries) != {n for n in names if old.read(n) != new.read(n)}
            ):
                raise ValueError("Unexpected submission changes")
        receipt = report / "submission_response.json"
        if (
            receipt.exists()
            and sha256(archive) != json.loads(receipt.read_text())["submission_sha256"]
        ):
            raise ValueError("Rebuilt archive differs from the evaluated version")
        archive.replace(output)
    manifest = {
        "organization": "Haopeng",
        "model": model,
        "base_job": parent_job,
        "base_archive_sha256": previous["archive_sha256"],
        "filename": output.name,
        "archive_sha256": sha256(output),
        "changed_files": sorted(entries),
        "identical_files": 18 - len(entries),
        "checks": checks,
        "task_ids": previous["task_ids"],
    }
    write_json(report / "submission_manifest.json", manifest)
    print(output, manifest["changed_files"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, choices=(21, 22), default=21)
    package(parser.parse_args().version)
