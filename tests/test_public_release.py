"""Exercise the standalone public helpers with synthetic inputs only."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cblue_project.tasks import TASKS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import export_ensemble
from export_text2dt_best import snap


def test_reported_means_and_leaderboard():
    scores = json.loads((ROOT / "results/scores.json").read_text(encoding="utf-8"))
    ranking = json.loads((ROOT / "results/leaderboard.json").read_text(encoding="utf-8"))
    for run in scores.values():
        assert len(run["metrics"]) == 19
        assert sum(run["metrics"].values()) / 19 == pytest.approx(run["score"], abs=1e-10)
    assert scores["v22"]["score"] == ranking["score"]
    assert scores["v22"]["model"] == ranking["model"]


def test_align_mention():
    assert snap("甲乙", "甲乙丙") == "甲乙"
    assert snap("甲乙丙丁戊", "前甲乙丙丁己后") == "甲乙丙丁己"
    assert snap("甲乙丙丁戊", "前甲乙丙丁己后", 0.9) is None
    assert snap("", "任意文本") is None


def test_mean_probabilities(monkeypatch):
    def predictor(p, device):
        return SimpleNamespace(
            task=TASKS["sts"],
            metadata={"model_type": "transformer", "labels": ["0", "1"]},
            predict=lambda rows: [{"scores": {"1": p, "0": 1 - p}} for _ in rows],
        )

    monkeypatch.setattr(export_ensemble, "Predictor", predictor)
    task, scores = export_ensemble.ensemble_scores([0.2, 0.6], [{}], "cpu")
    assert task == TASKS["sts"]
    np.testing.assert_allclose(scores, [[0.6, 0.4]])


def test_reload_local_relation_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from safetensors.torch import save_file
    from cblue_project.causal_linker import LinkModel
    from ensemble_causal import load

    config = transformers.BertConfig(vocab_size=20, hidden_size=16, num_hidden_layers=1,
                                     num_attention_heads=2, intermediate_size=32)
    encoder = transformers.BertModel(config)
    encoder.save_pretrained(tmp_path)
    source = LinkModel(encoder)
    save_file(source.projection.state_dict(), str(tmp_path / "link_head.safetensors"))
    restored = load(tmp_path, "cpu")
    assert not restored.training
    for key, value in source.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[key])
