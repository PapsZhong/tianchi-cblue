"""Decode with the weighted sum of two LoRA updates to the same base model."""

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from cblue_project.data import write_json
from lead_evaluation import read
from lead_tree_beam import predict
from refine_extraction import WORK
from train_instruction_extractor import load_model


@torch.no_grad()
def average_trees(project, rows, fallback, new_weight=0.5):
    base = project / "models/Qwen3-4B-Instruct-2507"
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    tok.padding_side = "left"
    first = project / "artifacts/iteration_20261118/text2dt_qwen/checkpoint"
    second = project / WORK / "tree_seed2026/checkpoint"
    model = PeftModel.from_pretrained(load_model(base), first, adapter_name="seed42")
    model.load_adapter(second, adapter_name="seed2026")
    names = ["seed42", "seed2026"]
    model.add_weighted_adapter(names, [1 - new_weight, new_weight], "average", combination_type="cat")
    model.set_adapter("average")
    # Check a block from every affected projection; the concatenation represents
    # the weighted sum of deltas, without multiplying averaged factors.
    for layer in model.modules():
        if hasattr(layer, "lora_A") and "average" in layer.lora_A:
            # New PEFT adapter storage can inherit BF16 from the frozen base.
            # Rebuild its two factors in the source adapters' calculation precision.
            a = layer.lora_A["average"].float().weight
            b = layer.lora_B["average"].float().weight
            pieces = [
                layer.lora_A[n].weight.float() * (w * layer.scaling[n] / layer.scaling["average"])
                for n, w in zip(names, [1 - new_weight, new_weight], strict=True)
            ]
            a.copy_(torch.cat(pieces, dim=0))
            b.copy_(torch.cat([layer.lora_B[n].weight.float() for n in names], dim=1))

            def block(n):
                return layer.scaling[n] * (
                    layer.lora_B[n].weight[:8].double() @ layer.lora_A[n].weight[:, :8].double()
                )

            torch.testing.assert_close(
                block("average"),
                (1 - new_weight) * block("seed42") + new_weight * block("seed2026"),
                rtol=1e-4,
                atol=1e-7,
            )
    if [r["text"] for r in rows] != [r["text"] for r in fallback]:
        raise ValueError("Fallback and input texts differ")
    return predict(model.eval(), tok, [{"text": r["text"]} for r in rows], fallback)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--new-weight", type=float, choices=[0.25, 0.5], default=0.5)
    args = parser.parse_args()
    project = args.project
    out = project / WORK
    rows = read(project / "data/alltasks_20261030/raw/Text2DT/Text2DT_dev.json")
    pred, diagnostics = average_trees(project, rows, read(out / "tree_dev_baseline.json"), args.new_weight)
    prefix = "average" if args.new_weight == 0.5 else "quarter"
    write_json(out / f"{prefix}_dev.json", pred)
    write_json(out / f"{prefix}_dev_diagnostics.json", diagnostics)
    print(diagnostics, flush=True)


if __name__ == "__main__":
    main()
