"""Finish a crashed seq2seq run: cold-reload verification plus test export."""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cblue_project.data import sha256, write_json
from train_seq2seq_tasks import (read_json, parse_events, parse_report, dialog_source,
                                 FIELDS)


@torch.no_grad()
def generate(model, tokenizer, texts, device, max_target, num_beams, batch_size=16):
    model.eval()
    outputs = []
    for start in range(0, len(texts), batch_size):
        inputs = tokenizer(texts[start:start + batch_size], return_tensors="pt", padding=True,
                           truncation=True, max_length=1024).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            generated = model.generate(**inputs, max_new_tokens=max_target, num_beams=num_beams)
        outputs.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["meddg", "mrg"])
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    model_dir, source = Path(args.model_dir), Path(args.source)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    metadata = json.loads((model_dir / "metadata.json").read_text())
    max_target, beams = metadata["max_target"], metadata["num_beams"]
    eval_batch = 32 if args.task == "meddg" else 16
    if args.task == "meddg":
        dev = read_json(source / "MedDG_dev.json")
        test = read_json(source / "MedDG_test.json")
        dev_sources = ["\n".join(r["history"])[-760:] for r in dev]
        test_sources = ["\n".join(r["history"])[-760:] for r in test]
        max_source = 448
    else:
        imcs = {key: read_json(source / f"IMCS-V2_{key}.json") for key in ("dev", "test")}
        dev_keys, test_keys = sorted(imcs["dev"]), sorted(imcs["test"])
        dev_sources = [dialog_source(imcs["dev"][key]) for key in dev_keys]
        test_sources = [dialog_source(imcs["test"][key]) for key in test_keys]
        max_source = 768
    checkpoint = model_dir / "checkpoint"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint).to(device)
    dev_raw = generate(model, tokenizer, dev_sources, device, max_target, beams, eval_batch)
    stored = json.loads((model_dir / "dev_raw_predictions.json").read_text())
    if dev_raw != stored:
        raise ValueError("Cold checkpoint reload changed dev predictions")
    write_json(model_dir / "restore_verification.json", {
        "dev_predictions_identical": True, "dev_count": len(dev_raw),
        "checkpoint_sha256": {p.name: sha256(p) for p in checkpoint.glob("*.safetensors")}})
    test_raw = generate(model, tokenizer, test_sources, device, max_target, beams, eval_batch)
    if args.task == "meddg":
        output = model_dir / "MedDG_test.json"
        write_json(output, [{"history": row["history"], "output": text.strip(), "id": row["id"]}
                            for row, text in zip(test, test_raw)])
    else:
        reports = {}
        for key, text in zip(test_keys, test_raw):
            reports[key] = parse_report(text.strip())
        bad = [key for key, report in reports.items() if any(not isinstance(report[f], str) for f in FIELDS)]
        if bad:
            raise ValueError("MRG fields invalid for " + str(bad[:3]))
        output = model_dir / "IMCS-V2-MRG_test.json"
        write_json(output, reports)
    print(json.dumps({"completed": True, "output": str(output),
                      "prediction_sha256": sha256(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
