"""CPU baselines and controlled feature ablations. Run from the project directory."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

# Keep small sparse workloads from oversubscribing multi-core hosts.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--tasks", nargs="+", choices=["qic", "qtr", "qqr", "sts"],
                    default=["qic", "qtr", "qqr", "sts"])
args = parser.parse_args()
for task in args.tasks:
    variants = [
        ("char12", ["--ngram-max", "2"]),
        ("char13", ["--ngram-max", "3"]),
    ]
    if task != "qic":
        variants.append(("char13_no_interactions", ["--ngram-max", "3", "--no-interactions"]))
    else:
        variants.append(("char13_balanced", ["--ngram-max", "3", "--balanced"]))
    for name, options in variants:
        command = [sys.executable, "-m", "cblue_project", "train", "--data", args.data,
                   "--task", task, "--output", str(Path(args.output) / task / name), *options]
        subprocess.run(command, check=True)
subprocess.run([sys.executable, "-m", "cblue_project", "report", "--artifacts", args.output,
                "--output", str(Path(args.output) / "reports")], check=True)
