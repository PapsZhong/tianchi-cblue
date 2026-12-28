import argparse
from cblue_project.comparison import compare_models
from cblue_project.submission import BASELINE_TASKS
from cblue_project.tasks import TASKS

parser = argparse.ArgumentParser()
parser.add_argument("--baselines", default="artifacts/real_cpu")
parser.add_argument("--candidates", default="artifacts/macbert")
parser.add_argument("--data", default="data/raw")
parser.add_argument("--output", default="artifacts/reports")
parser.add_argument("--tasks", nargs="+", choices=TASKS, default=BASELINE_TASKS)
args = parser.parse_args()
for row in compare_models(args.baselines, args.candidates, args.output, args.data, tasks=args.tasks):
    metric = row["primary_metric"]
    print(row["task"], metric, row["baseline"][metric], row["macbert"][metric], row["delta"])
