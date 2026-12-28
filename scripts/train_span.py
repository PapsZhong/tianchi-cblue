import argparse
from cblue_project.span_model import train_span

p = argparse.ArgumentParser()
for name in ("train", "dev", "base", "output"):
    p.add_argument("--"+name, required=True)
p.add_argument("--task", choices=["cmeee", "imcs_ner"], required=True)
p.add_argument("--epochs", type=int, default=6)
p.add_argument("--batch-size", type=int, default=16)
p.add_argument("--max-length", type=int, default=256)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--data-origin", default="mirror_pending_official_comparison")
a=p.parse_args()
train_span(a.train, a.dev, a.task, a.base, a.output, a.epochs, a.batch_size, a.max_length, a.seed,
           data_origin=a.data_origin)
