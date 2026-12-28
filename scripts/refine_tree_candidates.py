"""Export the four completions already explored by the v16 beam search."""

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from cblue_project.data import write_json
from lead_evaluation import read
from train_instruction_extractor import inputs, load_model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--project", type=Path, default=Path.cwd())
    args = parser.parse_args()
    project = args.project
    folder = project / "artifacts/refine_20261120"
    decisions = [
        folder / "text2dt_metrics.json",
        folder / "final/text2dt_metrics.json",
        folder / "verifier/text2dt_metrics.json",
    ]
    if args.split == "test" and not any(p.exists() and read(p)["accepted"] for p in decisions):
        raise ValueError("Development gate did not pass")
    final = folder / "final/text2dt_metrics.json"
    if (
        args.split == "test"
        and final.exists()
        and read(final)["selected"] in ("average_adapters", "quarter_adapter")
    ):
        print("Selected decoder directly generates test trees. No original n-best pool needed.")
        return
    rows = read(project / f"data/alltasks_20261030/raw/Text2DT/Text2DT_{args.split}.json")
    base = project / "models/Qwen3-4B-Instruct-2507"
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    tokenizer.padding_side = "left"
    adapter = project / "artifacts/iteration_20261118/text2dt_qwen/checkpoint"
    model = PeftModel.from_pretrained(load_model(base), adapter).eval()
    records = []
    for start in range(0, len(rows), 4):
        chunk = rows[start : start + 4]
        features = [{"input_ids": inputs(tokenizer, "text2dt", {"text": row["text"]})} for row in chunk]
        batch = tokenizer.pad(features, return_tensors="pt").to("cuda")
        outputs = model.generate(
            **batch,
            do_sample=False,
            num_beams=4,
            num_return_sequences=4,
            length_penalty=1.0,
            max_new_tokens=1024,
            pad_token_id=tokenizer.pad_token_id,
            use_cache=True,
            logits_to_keep=1,
        )
        texts = tokenizer.batch_decode(outputs[:, batch.input_ids.shape[1] :], skip_special_tokens=True)
        for i, row in enumerate(chunk):
            records.append({"text": row["text"], "completions": texts[4 * i : 4 * i + 4]})
        if len(records) % 20 == 0:
            print(f"{args.split} {len(records)}/{len(rows)}", flush=True)
    write_json(folder / f"tree_{args.split}_nbest.json", records)


if __name__ == "__main__":
    main()
