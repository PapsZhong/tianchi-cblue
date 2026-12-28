"""Regression checks for character offsets and query identity in the v18 iteration."""

import sys
from copy import deepcopy
from pathlib import Path

import pytest

pytest.importorskip("peft")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from grounded_causal import shifted
from grounded_ir_depth import fused
from grounded_pairs import split_groups


def test_nested_relation_offsets_follow_its_source_window():
    inner = {
        "type": "relation",
        "head": {"mention": "甲", "start_idx": 1, "end_idx": 2},
        "relation": 1,
        "tail": {"mention": "乙", "start_idx": 3, "end_idx": 4},
    }
    local = {"head": {"mention": "丙", "start_idx": 0, "end_idx": 1}, "relation": 2, "tail": inner}
    original = deepcopy(local)
    result = shifted(local, 8)
    assert local == original
    for span in (result["head"], result["tail"]["head"], result["tail"]["tail"]):
        assert ("前" * 8 + "丙甲和乙")[span["start_idx"] : span["end_idx"]] == span["mention"]


def test_truncated_ir_pool_recomputes_ranks_and_preserves_ties():
    pool = {"q": ["a", "b", "c", "outside"]}
    models = [{"q": ["outside", "c", "a", "b"]}, {"q": ["b", "a", "outside", "c"]}]
    assert fused(pool, models, 3, 0)["q"] == ["b", "c", "a"]
    with pytest.raises(ValueError, match="Missing document scores"):
        fused(pool, [{"q": ["a", "b"]}], 3, 0)


def test_swapped_symmetric_queries_never_cross_validation_partitions():
    rows = [{"a": a, "b": b} for a, b in [("甲", "乙"), ("丙", "丁"), ("乙", "甲"), ("戊", "己")]]
    select, check = map(set, split_groups(rows, ("a", "b"), symmetric=True))
    assert select.isdisjoint(check)
    assert select | check == set(range(4))
    assert {0, 2} <= select or {0, 2} <= check
