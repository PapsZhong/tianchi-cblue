"""Regression coverage for patient-title omission, ordered branches and fact indices."""

from pathlib import Path
import sys

import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from tree20_codec import decode, encode
from tree20_select import combine


@pytest.fixture
def example():
    return {
        "text": "甲患者@如发热或寒战，则使用药物乙，口服。",
        "tree": [
            {
                "role": "C",
                "logical_rel": "or",
                "triples": [["甲患者", "临床表现", "寒战"], ["甲患者", "临床表现", "发热"]],
            },
            {
                "role": "D",
                "logical_rel": "and",
                "triples": [["甲患者", "治疗药物", "药物乙"], ["药物乙", "用法用量", "口服"]],
            },
            {"role": "D", "logical_rel": "null", "triples": []},
        ],
    }


@pytest.mark.parametrize("mode", ["nested", "inventory"])
def test_round_trip_subjects_and_binary_branches(example, mode):
    assert decode(example["text"], encode(example, mode), mode) == example


@pytest.mark.parametrize(
    "raw", ['[[["临床表现","发热"]],[["则",[0]]]]', '[[["临床表现","发热"]],[["则",[true]]]]']
)
def test_inventory_rejects_invalid_pointers(example, raw):
    with pytest.raises(ValueError):
        decode(example["text"], raw, "inventory")


def test_missing_else_leaf_is_rejected(example):
    with pytest.raises(ValueError):
        decode(example["text"], '["若",[["临床表现","发热"]],["则",[]]]', "nested")


def test_fact_vote_only_combines_nodes_with_the_same_shape(example):
    full = example["tree"]
    short = [full[-1]]
    assert combine([short, full, full], "fact_consensus", None) == full


def test_first_well_formed_beam_wins_and_missing_candidates_fall_back(example):
    pytest.importorskip("peft")
    from tree20_train import highest_valid

    good = encode(example, "nested")
    candidates = ["[]", good, '["则",[]]']
    result, rank = highest_valid(candidates, {"text": example["text"]}, {}, "nested")
    assert (result, rank) == (example, 2)
    assert highest_valid(["[]"] * 3, {"text": example["text"]}, example, "nested") == (example, 0)
