import pytest

from cblue_project.medical_retrieval import mrr


def test_mrr_counts_first_ten_results_only():
    documents = [str(number) for number in range(1, 13)]
    predictions = [(qid, documents) for qid in ("first", "tenth", "eleventh")]
    labels = [("first", "1,8"), ("tenth", "10"), ("eleventh", "11")]
    assert mrr(predictions, labels) == pytest.approx((1 + 0.1) / 3)
