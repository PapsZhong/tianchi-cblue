"""Run independent fine tunes, one per explicitly selected GPU."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/raw")
parser.add_argument("--model", default="models/chinese-macbert-base")
parser.add_argument("--output", default="artifacts/macbert")
parser.add_argument("--gpus", nargs="+", type=int, default=[0])
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
parser.add_argument("--tasks", nargs="+", choices=["qic", "qtr", "qqr", "sts", "ctc"],
                    default=["qic", "qtr", "qqr", "sts"])
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--learning-rate", type=float, default=2e-5)
parser.add_argument("--max-length", type=int, default=128)
args = parser.parse_args()
tasks = list(dict.fromkeys(args.tasks))
if not args.gpus or len(set(args.gpus)) != len(args.gpus):
    parser.error("至少提供一张 GPU；GPU 编号不能重复")
output = Path(args.output)
output.mkdir(parents=True, exist_ok=True)
pending, running = tasks[:], []
try:
    while pending or running:
        used = {gpu for gpu, _, _, _ in running}
        for gpu in args.gpus:
            if not pending or gpu in used:
                continue
            task = pending.pop(0)
            directory = output / task / f"macbert_seed{args.seed}"
            directory.mkdir(parents=True, exist_ok=True)
            if (directory / "metadata.json").exists():
                print(f"Existing completed run, retained: {task}", flush=True)
                continue
            if (directory / "checkpoint").exists():
                raise RuntimeError(f"发现未完成实验 checkpoint，使用新输出目录：{directory}")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="4",
                       MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
            command = [sys.executable, "-m", "cblue_project", "train", "--backend", "transformer",
                       "--data", args.data, "--task", task, "--model-name", args.model,
                       "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
                       "--max-length", str(args.max_length), "--learning-rate", str(args.learning_rate),
                       "--seed", str(args.seed),
                       "--precision", args.precision, "--device", "cuda", "--output", str(directory)]
            log = (directory / "train.log").open("w", encoding="utf-8")
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            running.append((gpu, task, process, log))
            print(f"Started {task} on GPU {gpu}; log: {directory / 'train.log'}", flush=True)
        if running:
            # Bounded wait for a process; shell session remains pollable during training.
            process = running[0][2]
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        for entry in running[:]:
            gpu, task, process, log = entry
            status = process.poll()
            if status is not None:
                log.close()
                running.remove(entry)
                print(f"Finished {task}: exit {status}", flush=True)
                if status:
                    raise RuntimeError(f"{task} 训练失败，查看 train.log")
except BaseException:
    for _, _, process, log in running:
        process.terminate()
        process.wait(timeout=30)
        log.close()
    raise
