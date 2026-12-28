from types import SimpleNamespace

import numpy as np
import pytest

from cblue_project.predict import Predictor
from cblue_project.tasks import TASKS


def test_ensemble_aligns_label_keys_and_uses_member_weights():
    predictor = object.__new__(Predictor)
    predictor.task = TASKS["sts"]
    predictor.metadata = {"model_type": "probability_ensemble", "score_type": "mean_probability"}
    predictor.weights = np.asarray([.25, .75])
    # Member dictionaries intentionally use opposite key orders.
    predictor.members = [
        SimpleNamespace(predict=lambda rows: [{"scores": {"0": .9, "1": .1}} for _ in rows]),
        SimpleNamespace(predict=lambda rows: [{"scores": {"1": .8, "0": .2}} for _ in rows]),
    ]
    prediction = predictor.predict([{"text1": "检查", "text2": "费用"}])[0]
    assert prediction["label"] == "1"
    assert prediction["scores"] == pytest.approx({"0": .375, "1": .625})
