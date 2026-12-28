import json
import zipfile

import numpy as np
import pytest

from cblue_project.baseline import train_baseline
from cblue_project.data import (audit_dataset, import_dataset, load_records, load_split,
                                split_path, write_json)
from cblue_project.demo import make_demo
from cblue_project.evaluation import compute_metrics
from cblue_project.features import MedicalTextFeatures
from cblue_project.predict import Predictor, check_submission, predict_file
from cblue_project.tasks import TASKS


@pytest.fixture()
def demo(tmp_path):
    root = tmp_path / "data"
    make_demo(root)
    return root


@pytest.mark.parametrize("task", TASKS)
def test_end_to_end_all_tasks(demo, tmp_path, task):
    audit = audit_dataset(demo, task)
    assert audit["data_origin"] == "synthetic_demo"
    assert set(audit["text_overlap"].values()) == {0}
    output = tmp_path / "model"
    metrics = train_baseline(demo, task, output)
    assert metrics["primary_metric"] == TASKS[task].metric
    assert metrics["evaluation_count"] == audit["splits"]["dev"]["count"]
    assert 0 <= metrics["accuracy"] <= 1
    assert len(metrics["confusion_matrix"]) == len(TASKS[task].labels)
    assert (output / "errors.csv").exists()
    assert Predictor(output).metadata["data_origin"] == "synthetic_demo"
    prediction = tmp_path / "prediction.json"
    predict_file(output, split_path(demo, task, "test"), prediction)
    assert check_submission(split_path(demo, task, "test"), prediction, task)["valid"]
    with pytest.raises(ValueError, match="已有模型"):
        train_baseline(demo, task, output)


def test_reader_rejects_invalid_qtr_and_missing_qqr_fields(tmp_path):
    path = tmp_path / "rows.json"
    write_json(path, [{"id": "1", "query": "检查", "title": "检查", "label": "3"}])
    assert load_records(path, "qtr")[0]["label"] == "3"
    with pytest.raises(ValueError, match="query1"):
        load_records(path, "qqr")
    write_json(path, [{"id": "1", "query": "检查", "title": "检查", "label": "4"}])
    with pytest.raises(ValueError, match="标签"):
        load_records(path, "qtr")


def test_qqr_historical_na_is_folded_only_for_training(tmp_path):
    path = tmp_path / "rows.json"
    rows = [{"id": "1", "query1": "费用", "query2": "治疗", "label": "NA"}]
    write_json(path, rows)
    assert load_records(path, "qqr")[0]["label"] == "0"
    raw = tmp_path / "raw.json"
    write_json(raw, [{k: v for k, v in rows[0].items() if k != "label"}])
    with pytest.raises(ValueError, match="规范字符串"):
        check_submission(raw, path, "qqr")


def test_reader_rejects_duplicate_ids_and_blank_text(tmp_path):
    path = tmp_path / "rows.json"
    row = {"id": "1", "query": "检查费用", "label": "医疗费用"}
    write_json(path, [row, row])
    with pytest.raises(ValueError, match="重复 id"):
        load_records(path, "qic")
    write_json(path, [dict(row, query="  ")])
    with pytest.raises(ValueError, match="非空字符串"):
        load_records(path, "qic")


def test_features_fit_only_training_and_keep_pair_direction():
    rows = [{"query1": "高血压", "query2": "高血压费用"},
            {"query1": "治疗", "query2": "费用"}]
    features = MedicalTextFeatures(("query1", "query2")).fit(rows)
    vocab = dict(features.vectorizer_.vocabulary_)
    x = features.transform(rows)
    swapped = features.transform([{ "query1": rows[0]["query2"], "query2": rows[0]["query1"]}])
    assert (x[0] != swapped[0]).nnz > 0
    features.transform([{"query1": "斑马", "query2": "量子"}])
    assert features.vectorizer_.vocabulary_ == vocab
    assert "斑马" not in vocab
    assert np.isfinite(x.data).all()


def test_provenance_changes_if_files_are_modified(demo):
    rows = load_split(demo, "qic", "train")
    rows[0]["query"] += "。"
    write_json(split_path(demo, "qic", "train"), rows)
    assert audit_dataset(demo, "qic")["data_origin"] == "unverified_local"


def test_zip_import_never_extracts_paths(demo, tmp_path):
    archive = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("../../outside.txt", "bad")
        for path in demo.rglob("KUAKE-QIC_*.json"):
            handle.write(path, "bundle/KUAKE-QIC/" + path.name)
    imported = tmp_path / "imported"
    manifest = import_dataset(archive, imported)
    assert manifest["data_origin"] == "user_provided_cblue_format"
    assert not (tmp_path / "outside.txt").exists()
    assert audit_dataset(imported, "qic")["manifest_hashes_match"]
    with pytest.raises(ValueError, match="必须为空"):
        import_dataset(archive, imported)


def test_submission_preserves_ids_order_and_text(demo, tmp_path):
    raw = split_path(demo, "qic", "test")
    rows = load_records(raw, "qic", require_labels=False)
    predictions = [dict(row, label="其他") for row in rows]
    predictions.reverse()
    path = tmp_path / "pred.json"
    write_json(path, predictions)
    with pytest.raises(ValueError, match="发生变化"):
        check_submission(raw, path, "qic")


def test_metric_uses_full_label_universe():
    metrics = compute_metrics([{"label": "0"}], ["0"], "sts")
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == .5


def test_qtr_empty_title_is_preserved(demo, tmp_path):
    path = tmp_path / "empty-title.json"
    write_json(path, [{"id": "1", "query": "检查费用", "title": ""}])
    assert load_records(path, "qtr", require_labels=False)[0]["title"] == ""
    output = tmp_path / "model"
    train_baseline(demo, "qtr", output)
    pred_path = tmp_path / "pred.json"
    predict_file(output, path, pred_path)
    assert check_submission(path, pred_path, "qtr")["valid"]


def test_api_validation_and_provenance(demo, tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from cblue_project.api import create_app
    output = tmp_path / "model"
    train_baseline(demo, "qic", output)
    client = TestClient(create_app(output))
    assert client.get("/health").json()["data_origin"] == "synthetic_demo"
    result = client.post("/predict", json={"records": [{"query": "高血压怎么治疗"}]})
    assert result.status_code == 200
    assert result.json()["results"][0]["score_type"] == "svm_margin_not_probability"
    assert client.post("/predict", json={"records": [{}]}).status_code == 422
    assert client.post("/predict", json={"records": []}).status_code == 422
    assert client.post("/predict", json={"records": [{"query": ""}]}).status_code == 422
    assert client.post("/predict", json={"records": [{"query": "a" * 4001}]}).status_code == 422
