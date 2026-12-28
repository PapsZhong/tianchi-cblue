import json
import zipfile

import pytest

from cblue_project.data import sha256, split_path, write_json
from cblue_project.demo import make_demo
from cblue_project.submission import prepare_submission
from cblue_project.tasks import TASKS


def submission_fixture(tmp_path):
    raw = tmp_path / "data"
    predictions = tmp_path / "predictions"
    make_demo(raw)
    checks = []
    for key, task in TASKS.items():
        source = split_path(raw, key, "test")
        rows = json.loads(source.read_text())
        output = predictions / source.name
        write_json(output, [dict(row, label=task.labels[0]) for row in rows])
        checks.append({"task": key, "exit_code": 0, "raw_sha256": sha256(source),
                       "prediction_sha256": sha256(output)})
    report = tmp_path / "format_checks.json"
    write_json(report, {"checks": checks})
    return raw, predictions, report


def test_submission_zip_preserves_exact_files_and_is_deterministic(tmp_path):
    raw, predictions, checks = submission_fixture(tmp_path)
    output = tmp_path / "submit.zip"
    first = prepare_submission(raw, predictions, checks, output, tmp_path / "manifest.json")
    second = prepare_submission(raw, predictions, checks, output, tmp_path / "manifest.json")
    assert first["archive_sha256"] == second["archive_sha256"]
    assert first["official_scores"] is None and first["official_rank"] is None
    with zipfile.ZipFile(output) as archive:
        assert len(archive.namelist()) == 4
        assert all("/" not in name for name in archive.namelist())
        for filename in archive.namelist():
            assert archive.read(filename) == (predictions / filename).read_bytes()


def test_submission_refuses_predictions_changed_after_format_check(tmp_path):
    raw, predictions, checks = submission_fixture(tmp_path)
    path = predictions / "KUAKE-QIC_test.json"
    rows = json.loads(path.read_text())
    rows[0]["label"] = TASKS["qic"].labels[1]
    write_json(path, rows)
    with pytest.raises(ValueError, match="指纹不一致"):
        prepare_submission(raw, predictions, checks, tmp_path / "submit.zip", tmp_path / "manifest.json")
    assert not (tmp_path / "submit.zip").exists()


def test_five_task_submission_includes_ctc_and_rejects_missing_check(tmp_path):
    raw, predictions, checks = submission_fixture(tmp_path)
    output = tmp_path / "five.zip"
    manifest = prepare_submission(raw, predictions, checks, output, tmp_path / "manifest.json", tasks=TASKS)
    assert set(manifest["task_ids"]) == {96, 97, 99, 100, 101}
    with zipfile.ZipFile(output) as archive:
        assert len(archive.namelist()) == 5
        assert archive.read("CHIP-CTC_test.json") == (predictions / "CHIP-CTC_test.json").read_bytes()
    report = json.loads(checks.read_text())
    report["checks"] = [r for r in report["checks"] if r["task"] != "ctc"]
    write_json(checks, report)
    with pytest.raises(ValueError, match="ctc 缺少"):
        prepare_submission(raw, predictions, checks, tmp_path / "rejected.zip",
                           tmp_path / "rejected.json", tasks=TASKS)
    assert not (tmp_path / "rejected.zip").exists()
