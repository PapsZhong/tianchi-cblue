"""Compare the deployed tree extractor with a train-only retrieved demonstration."""

import argparse
import json
from pathlib import Path

import numpy as np
from peft import PeftModel
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
from transformers import AutoTokenizer

from cblue_project.data import write_json
from cblue_project.instruction_extraction import SYSTEM, decode_all, evaluate, prompt, target
from lead_evaluation import WORK, baseline_file, halves, read
from train_instruction_extractor import load_model


@torch.inference_mode()
def run(model, tok, rows, train, index, corpus):
    scores = (index.transform([row["text"] for row in rows]) @ corpus.T).toarray()
    raw = []
    for start in range(0, len(rows), 8):
        ids = []
        for pos in range(start, min(start + 8, len(rows))):
            example = train[int(np.argmax(scores[pos]))]
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt("text2dt", example)},
                {"role": "assistant", "content": target("text2dt", example)},
                {"role": "user", "content": prompt("text2dt", {"text": rows[pos]["text"]})},
            ]
            ids.append(
                {"input_ids": tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)}
            )
        batch = tok.pad(ids, return_tensors="pt").to("cuda")
        output = model.generate(
            **batch,
            do_sample=False,
            num_beams=1,
            max_new_tokens=1024,
            pad_token_id=tok.pad_token_id,
            use_cache=True,
            logits_to_keep=1,
        )
        raw.extend(tok.batch_decode(output[:, batch.input_ids.shape[1] :], skip_special_tokens=True))
        print(f"Decoded {len(raw)}/{len(rows)}", flush=True)
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    p = parser.parse_args().project
    data = p / "data/alltasks_20261030"
    src = data / "raw/Text2DT"
    out = p / WORK
    model_dir = p / "artifacts/iteration_20261118/text2dt_qwen"
    base = p / "models/Qwen3-4B-Instruct-2507"
    train = read(src / "Text2DT_train.json")
    dev = read(src / "Text2DT_dev.json")
    idx = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    corpus = idx.fit_transform([r["text"] for r in train])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    tok.padding_side = "left"
    model = (
        PeftModel.from_pretrained(load_model(base), model_dir / "checkpoint")
        .merge_and_unload(safe_merge=True)
        .eval()
    )
    original = read(model_dir / "dev_predictions.json")
    raw = run(model, tok, dev, train, idx, corpus)
    cand, diag = decode_all("text2dt", dev, raw, original)

    def metric(pred, subset):
        score = evaluate("text2dt", [pred[i] for i in subset], [dev[i] for i in subset], data)
        return {k: v for k, v in score.items() if k != "official_output"}

    tune, hold = halves([r["text"] for r in dev])
    groups = {"all": list(range(len(dev))), "tune": tune, "holdout": hold}
    before = {k: metric(original, v) for k, v in groups.items()}
    after = {k: metric(cand, v) for k, v in groups.items()}
    passed = (
        after["all"]["tree_level_score"] >= before["all"]["tree_level_score"] + 0.005
        and all(after[k]["tree_level_score"] > before[k]["tree_level_score"] for k in ["tune", "holdout"])
        and after["all"]["triplet_f1"] >= before["all"]["triplet_f1"] - 0.005
        and diag["raw_parse_success_rate"] >= 0.95
    )
    write_json(
        out / "text2dt_metrics.json",
        {
            "baseline": before,
            "candidate": after,
            "accepted": passed,
            "diagnostics": diag,
            "train_examples": len(train),
            "dev_examples": len(dev),
            "method": "one train exemplar, greedy merged adapter",
        },
    )
    print(before, after, passed, flush=True)
    if passed:
        test = read(src / "Text2DT_test.json")
        fallback = json.loads(baseline_file(p, "Text2DT_test.json"))
        raw = run(model, tok, test, train, idx, corpus)
        pred, test_diag = decode_all("text2dt", test, raw, fallback)
        write_json(out / "Text2DT_test.json", pred)
        write_json(out / "text2dt_export_diagnostics.json", test_diag)


if __name__ == "__main__":
    main()
