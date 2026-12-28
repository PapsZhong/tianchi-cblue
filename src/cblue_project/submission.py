"""Prepare a deterministic Tianchi ZIP without changing tested prediction bytes."""
import json
from pathlib import Path
import zipfile

from .data import sha256, split_path, write_json
from .predict import check_submission
from .tasks import TASKS


TIANCHI_TASKS = {"qic": 97, "sts": 99, "qtr": 100, "qqr": 101, "ctc": 96}
BASELINE_TASKS = ("qic", "qtr", "qqr", "sts")


def prepare_submission(raw_root, predictions, official_checks, output, manifest_output, tasks=BASELINE_TASKS):
    tasks = list(dict.fromkeys(tasks))
    if not tasks or any(key not in TIANCHI_TASKS for key in tasks):
        raise ValueError("必须选择已支持的提交任务")
    output, predictions = Path(output), Path(predictions)
    report = json.loads(Path(official_checks).read_text(encoding="utf-8"))
    checks = {row["task"]: row for row in report.get("checks", [])}
    selected = []
    for key in tasks:
        task = TASKS[key]
        raw = split_path(raw_root, key, "test")
        prediction = predictions / raw.name
        validation = check_submission(raw, prediction, key)
        check = checks.get(key)
        if not check or check.get("exit_code") != 0:
            raise ValueError(f"{key} 缺少成功的官方格式检查记录")
        if check.get("raw_sha256") != sha256(raw) or check.get("prediction_sha256") != sha256(prediction):
            raise ValueError(f"{key} 原始数据或预测与官方格式检查时的指纹不一致")
        selected.append({"task": key, "task_name": task.name, "task_id": TIANCHI_TASKS[key],
                         "filename": prediction.name, "count": validation["count"],
                         "prediction_sha256": sha256(prediction), "raw_sha256": sha256(raw)})
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for row in selected:
            info = zipfile.ZipInfo(row["filename"], date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, (predictions / row["filename"]).read_bytes())
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None or sorted(archive.namelist()) != sorted(r["filename"] for r in selected):
            raise ValueError("ZIP 校验失败")
    temporary.replace(output)
    manifest = {
        "status": "prepared_not_submitted", "authenticated_submission": False,
        "target_url": "https://tianchi.aliyun.com/dataset/95414/submission",
        "data_reference_url": "https://tianchi.aliyun.com/dataset/177390",
        "datalab_id": 95414, "datalab_config_id": 27, "season": "CBLUE3.0",
        "task_ids": [r["task_id"] for r in selected],
        "archive": str(output), "archive_sha256": sha256(output),
        "archive_bytes": output.stat().st_size, "files": selected,
        "official_format_checker_source": report.get("source"),
        "official_job_id": None, "official_scores": None, "official_rank": None,
        "note": "本地格式校验和打包完成；尚未在登录账号下上传或评测。不能从开发集分数推算官方排名。",
    }
    write_json(manifest_output, manifest)
    return manifest
