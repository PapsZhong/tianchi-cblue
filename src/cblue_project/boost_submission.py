"""Package the 18-file archive, replacing only predictions that improved on dev."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from .clinical_finding import FILENAME as MDC_FILENAME, validate_finding
from .data import sha256, write_json
from .expanded_submission import FIELDS as MRG_FIELDS
from .full_submission import SPECS, validate_remaining
from .medical_retrieval import read_tsv
from .predict import check_submission
from .remaining_tasks import read_records
from .submission import TIANCHI_TASKS
from .tasks import get_task

BOOST_BASE_SHA = "191afd0d01e91bc10bcccfae75f07c9ab520eddc652c3bc03916108f46ec2ea7"
CLASSIFICATION = {"qic", "qtr", "qqr", "sts", "ctc"}


def read_mrg_test(path):
    records = read_records(path)
    if not isinstance(records, dict):
        raise ValueError("MRG 预测需要以对话 ID 为键的对象")
    return records


def validate_mrg(source, prediction):
    prediction = Path(prediction)
    raw = read_records(source)
    records = read_mrg_test(prediction)
    if sorted(records) != sorted(raw):
        raise ValueError("MRG 对话 ID 集合改变")
    for key, report in records.items():
        if set(report) != set(MRG_FIELDS):
            raise ValueError("MRG 报告字段不完整: " + key)
        if any(not isinstance(report[field], str) for field in MRG_FIELDS):
            raise ValueError("MRG 字段必须为字符串: " + key)
    return {"task": "mrg", "filename": prediction.name, "count": len(records),
            "source_sha256": sha256(source), "prediction_sha256": sha256(prediction)}


def validate_classification(key, raw_root, prediction):
    from .data import split_path
    raw = split_path(raw_root, key, "test")
    validation = check_submission(raw, prediction, key)
    return {"task": key, "filename": prediction.name, "task_id": TIANCHI_TASKS[key],
            "count": validation["count"], "source_sha256": sha256(raw),
            "prediction_sha256": sha256(prediction)}


def check_official(task, source, filename, predictions, checkers):
    proc = subprocess.run([sys.executable, str((checkers / SPECS[task][2]).resolve()),
                           str(Path(source).resolve()), filename],
                          cwd=Path(predictions).resolve(), capture_output=True, text=True, timeout=90)
    if proc.returncode or "Format Check Success!" not in proc.stdout:
        raise ValueError("Official checker failed " + task + ": " + proc.stdout[-500:] + proc.stderr[-500:])


def package_boost(base_archive, replacements, output, reports, *, data=None, raw_root="data/raw",
                  mdc_source="data/mdc_official_20261030", checker_data="data/alltasks_20261030"):
    base_archive, output, reports = Path(base_archive), Path(output), Path(reports)
    if sha256(base_archive) != BOOST_BASE_SHA:
        raise ValueError("Wrong evaluated base archive (expected job 50297 archive)")
    if data is not None:
        data = Path(data)
        manifest = json.loads((data / "source_manifest.json").read_text(encoding="utf-8"))
        for name, entry in manifest["files"].items():
            if sha256(data / name) != entry["sha256"]:
                raise ValueError("Official source changed: " + name)
    checkers = Path(checker_data) / "official_checkers"
    with zipfile.ZipFile(base_archive) as z:
        payload = {name: z.read(name) for name in z.namelist()}
    if len(payload) != 18:
        raise ValueError("Expected eighteen-file base archive")
    replaced, checks = [], []
    for key, prediction in replacements.items():
        prediction = Path(prediction)
        if key in SPECS:
            filename = SPECS[key][0]
            if prediction.name != filename:
                raise ValueError("Wrong prediction filename for " + key)
            source = Path(checker_data) / "raw" / SPECS[key][3] / filename
            corpus_ids = ({a for a, _ in read_tsv(Path(checker_data) / "raw/KUAKE-IR/corpus.tsv")}
                          if key == "ir" else None)
            row = validate_remaining(key, source, prediction, corpus_ids)
            check_official(key, source, filename, prediction.parent, checkers)
            row["official_checker_passed"] = True
        elif key == "mdc":
            row = validate_finding(Path(mdc_source) / "CHIP-MDCFNPC_test.jsonl", prediction)
        elif key == "mrg":
            row = validate_mrg(Path("data/top10_official_20261030/mirror_imcs/IMCS-V2_test.json"), prediction)
        elif key == "cdn":
            from cblue_project.boost_cdn import validate_cdn_generative
            row = validate_cdn_generative(
                Path("data/top10_official_20261030/raw/CHIP-CDN/CHIP-CDN_test.json"), prediction)
        elif key in CLASSIFICATION:
            row = validate_classification(key, raw_root, prediction)
        else:
            raise ValueError("Unknown replacement task " + key)
        if row["filename"] not in payload:
            raise ValueError("Prediction not in base archive: " + row["filename"])
        payload[row["filename"]] = prediction.read_bytes()
        replaced.append({"task": key, **{k: v for k, v in row.items() if k != "task"}})
        checks.append(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, contents in sorted(payload.items()):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, contents)
    with zipfile.ZipFile(output) as z:
        if z.testzip() is not None or sorted(z.namelist()) != sorted(payload):
            raise ValueError("ZIP integrity check failed")
    if output.stat().st_size > 100 * 1024 * 1024:
        raise ValueError("Archive too large")
    report = {"status": "prepared_not_submitted", "base_job_id": 50297,
              "base_archive_sha256": BOOST_BASE_SHA, "archive_sha256": sha256(output),
              "archive_bytes": output.stat().st_size, "filename": output.name,
              "replaced_files": replaced, "replaced_count": len(replaced),
              "file_count": len(payload), "checks": checks}
    write_json(reports / "submission_manifest.json", report)
    return report
