"""Train a flattened dialogue/candidate classifier with the audited trainer."""
import argparse
from cblue_project.neural import train_neural

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--task", choices=["dac", "cdn_rerank"], required=True)
p.add_argument("--model", required=True)
p.add_argument("--output", required=True)
p.add_argument("--epochs", type=int, default=5)
p.add_argument("--batch-size", type=int, default=32)
p.add_argument("--max-length", type=int, default=192)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--learning-rate", type=float, default=3e-5)
a = p.parse_args()
train_neural(a.data, a.task, a.output, model_name=a.model, epochs=a.epochs,
             batch_size=a.batch_size, max_length=a.max_length, seed=a.seed,
             learning_rate=a.learning_rate, precision="bf16", device="cuda", patience=2)
