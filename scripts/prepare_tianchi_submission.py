import argparse
from cblue_project.submission import prepare_submission
from cblue_project.submission import BASELINE_TASKS, TIANCHI_TASKS

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/raw")
parser.add_argument("--predictions", default="artifacts/macbert_submissions")
parser.add_argument("--official-checks", default="artifacts/reports/macbert_official_format_checks.json")
parser.add_argument("--output", default="submissions/cblue3_macbert_four_tasks.zip")
parser.add_argument("--manifest", default="artifacts/reports/tianchi_submission_manifest.json")
parser.add_argument("--tasks", nargs="+", choices=TIANCHI_TASKS, default=BASELINE_TASKS)
args = parser.parse_args()
result = prepare_submission(args.data, args.predictions, args.official_checks, args.output, args.manifest, args.tasks)
print(result["archive"], result["archive_bytes"], "bytes")
print("Task IDs:", result["task_ids"])
print("Status:", result["status"], "SHA256:", result["archive_sha256"])
