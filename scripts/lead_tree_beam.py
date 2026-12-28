"""Check whether a fixed four-beam decoder improves the deployed tree extractor."""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from cblue_project.data import write_json
from cblue_project.instruction_extraction import decode_all, evaluate
from lead_evaluation import WORK, baseline_file, halves, read
from train_instruction_extractor import inputs, load_model


@torch.inference_mode()
def predict(model, tokenizer, rows, fallback):
    raw = []
    for start in range(0, len(rows), 4):
        features = [{"input_ids": inputs(tokenizer, "text2dt", row)} for row in rows[start : start + 4]]
        batch = tokenizer.pad(features, return_tensors="pt").to("cuda")
        answers = model.generate(
            **batch,
            do_sample=False,
            num_beams=4,
            length_penalty=1.0,
            max_new_tokens=1024,
            pad_token_id=tokenizer.pad_token_id,
            use_cache=True,
            logits_to_keep=1,
        )
        raw.extend(tokenizer.batch_decode(answers[:, batch.input_ids.shape[1] :], skip_special_tokens=True))
        if len(raw) % 20 == 0:
            print(f"Decoded {len(raw)}/{len(rows)}", flush=True)
    return decode_all("text2dt", rows, raw, fallback)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    project = parser.parse_args().project
    checkpoint = project / "artifacts/iteration_20261118/text2dt_qwen"
    data = project / "data/alltasks_20261030"
    source = data / "raw/Text2DT"
    output = project / WORK / "beam"
    base = project / "models/Qwen3-4B-Instruct-2507"
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    tokenizer.padding_side = "left"
    model = PeftModel.from_pretrained(load_model(base), checkpoint / "checkpoint").eval()
    dev = read(source / "Text2DT_dev.json")
    original = read(checkpoint / "dev_predictions.json")
    pred, diag = predict(model, tokenizer, dev, original)
    tune, holdout = halves([row["text"] for row in dev])
    groups = {"all": range(len(dev)), "tune": tune, "holdout": holdout}
    scores = {}
    for name, rows in (("baseline", original), ("candidate", pred)):
        scores[name] = {}
        for group, indices in groups.items():
            metric = evaluate("text2dt", [rows[i] for i in indices], [dev[i] for i in indices], data)
            scores[name][group] = {k: v for k, v in metric.items() if k != "official_output"}
    difference = {
        g: scores["candidate"][g]["tree_level_score"] - scores["baseline"][g]["tree_level_score"]
        for g in groups
    }
    accepted = (
        difference["all"] >= 0.01
        and min(difference["tune"], difference["holdout"]) > 0
        and scores["candidate"]["all"]["triplet_f1"] >= scores["baseline"]["all"]["triplet_f1"] - 0.005
        and diag["raw_parse_success_rate"] >= 0.95
    )
    write_json(
        output / "text2dt_metrics.json",
        {
            **scores,
            "accepted": accepted,
            "diagnostics": diag,
            "method": "beam width 4, unmerged adapter, no demonstration",
        },
    )
    print(difference, "accepted =", accepted, flush=True)
    if accepted:
        test = read(source / "Text2DT_test.json")
        fallback = json.loads(baseline_file(project, "Text2DT_test.json"))
        pred, diagnostics = predict(model, tokenizer, test, fallback)
        if diagnostics["raw_parse_success_rate"] < 0.95:
            raise ValueError("Test parse success below expected minimum")
        write_json(output / "Text2DT_test.json", pred)
        write_json(output / "test_diagnostics.json", diagnostics)


if __name__ == "__main__":
    main()
