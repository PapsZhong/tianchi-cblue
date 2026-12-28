import json

import pytest

from cblue_project.comparison import bootstrap_difference, compare_models
from cblue_project.data import write_json


def test_paired_bootstrap_keeps_prediction_alignment():
    result = bootstrap_difference(["0", "1"] * 5, ["1", "0"] * 5, ["0", "1"] * 5,
                                  "accuracy", ("0", "1"), samples=30)
    assert result["lower"] == result["upper"] == 1.0
    result = bootstrap_difference(["0", "1"] * 5, ["0", "1"] * 5, ["0", "1"] * 5,
                                  "macro_f1", ("0", "1"), samples=30)
    assert result["lower"] == result["upper"] == 0.0


def test_comparison_refuses_different_data_fingerprints(tmp_path):
    for name, model_type, digest in (("svm", "tfidf_linear_svm", "original"),
                                     ("neural", "transformer", "changed")):
        directory = tmp_path / name / "qic"
        write_json(directory / "metrics.json", {"task": "qic", "primary_metric": "accuracy",
                                                "accuracy": .8, "config": {"model_type": model_type}})
        write_json(directory / "data_audit.json", {"splits": {"train": {"sha256": digest},
                                                               "dev": {"sha256": "same"}}})
    with pytest.raises(ValueError, match="数据指纹不同"):
        compare_models(tmp_path / "svm", tmp_path / "neural", tmp_path / "report")
