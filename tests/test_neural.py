"""Offline integration: tiny random BERT tests code, not pretrained model quality."""
import pytest


def test_offline_tiny_bert_train_reload_and_predict(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
    from cblue_project.data import split_path, write_json
    from cblue_project.neural import train_neural
    from cblue_project.predict import Predictor
    torch.set_num_threads(1)
    model_path = tmp_path / "tiny-model"
    model_path.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + list("高血压糖尿病治疗费用多少")
    (model_path / "vocab.txt").write_text("\n".join(dict.fromkeys(vocab)) + "\n")
    tokenizer = BertTokenizerFast(vocab_file=str(model_path / "vocab.txt"), do_lower_case=False)
    tokenizer.save_pretrained(model_path)
    model = BertForSequenceClassification(BertConfig(
        vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=24, max_position_embeddings=64, num_labels=2,
    ))
    model.save_pretrained(model_path)
    data = tmp_path / "data"
    for split in ("train", "dev"):
        write_json(split_path(data, "sts", split), [
            {"id": f"{split}-{i}", "text1": "高血压治疗", "text2": b, "label": label,
             "category": "synthetic_test"}
            for i, (b, label) in enumerate([
                ("高血压治疗", "1"), ("糖尿病费用", "0"), ("治疗费用多少", "0"),
            ])
        ])
    output = tmp_path / "trained"
    result = train_neural(data, "sts", output, model_name=str(model_path), epochs=1,
                          batch_size=2, accumulation_steps=2, max_length=24, device="cpu")
    assert result["data_origin"] == "unverified_local"
    assert result["config"]["best_epoch"] == 1
    assert result["config"]["epochs_completed"] == 1
    assert result["config"]["inference_precision"] == "fp32"
    assert (output / "checkpoint" / "model.safetensors").exists()
    predictor = Predictor(output, device="cpu")
    predictions = predictor.predict([{"text1": "高血压治疗", "text2": "高血压费用"}])
    assert predictions[0]["label"] in ("0", "1")
    assert abs(sum(predictions[0]["scores"].values()) - 1.0) < 1e-5
    ensemble = tmp_path / "ensemble"
    write_json(ensemble / "metadata.json", {
        "task": "sts", "model_type": "probability_ensemble", "config": {},
        "labels": ["0", "1"], "score_type": "uncalibrated_mean_softmax_probability",
        "members": [{"path": "../trained", "weight": 1}, {"path": "../trained", "weight": 3}],
    })
    mixed = Predictor(ensemble, "cpu").predict([{"text1": "高血压治疗", "text2": "高血压费用"}])
    assert mixed[0]["label"] == predictions[0]["label"]
    for label in ("0", "1"):
        assert mixed[0]["scores"][label] == pytest.approx(predictions[0]["scores"][label])
    invalid = __import__("json").loads((ensemble / "metadata.json").read_text())
    invalid["members"][0]["weight"] = -1
    write_json(ensemble / "metadata.json", invalid)
    with pytest.raises(ValueError, match="权重"):
        Predictor(ensemble, "cpu")
    with pytest.raises(ValueError, match="bf16"):
        train_neural(data, "sts", tmp_path / "invalid-bf16", device="cpu", precision="bf16")
