import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rank21_cdn import decode
from rank21_mrg import source
from rank21_sr import inputs
from rank22_cdn import choose


def test_diagnosis_baseline_uses_original_candidates_and_caps_at_three():
    row = {
        "base": ["A", "B", "C", "D"],
        "ce": {"A": 0.91, "B": 0.9, "C": 0.85, "D": 0.8, "Z": 0.99},
        "dense": [("Z", 1.0)],
        "gen": ["Z"],
    }
    assert decode(row, "v20") == ["A", "B", "C"]
    assert set(decode(row, (0.35, 0.18, 0.4))) == {"A", "B", "C", "D", "Z"}


def test_report_keeps_chief_complaint_and_both_dialogue_ends():
    dialog = {
        "self_report": "自述内容",
        "diagnosis": "标签应排除",
        "dialogue": [
            {"speaker": "患者", "sentence": "开头" + "长" * 800},
            {"speaker": "医生", "sentence": "结尾"},
        ],
    }
    text = source(dialog)
    assert all(word in text for word in ("自述内容", "患者：开头", "医生：结尾"))
    assert "标签应排除" not in text


def test_symptom_input_marks_the_queried_occurrence():
    turns = [
        {"speaker": "患者", "sentence": "咳嗽加重又咳嗽"},
        {"speaker": "医生", "sentence": "持续多久？"},
    ]
    marked, context = inputs(turns, 0, 5, 7)
    assert marked == "患者：咳嗽加重又【咳嗽】"
    assert context == "医生：持续多久？"


def test_diagnosis_verifier_keeps_the_best_below_threshold_and_caps_predictions():
    scored = [[("旧首选", 0.8, 0.1), ("新首选", 0.1, 0.7)]]
    assert choose(scored, 0.85, 0.9) == [["新首选"]]
    tied = [(str(i), 1.0, 1.0) for i in range(15)]
    assert choose([tied], 0.35, 1.0) == [[str(i) for i in range(12)]]
