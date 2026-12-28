import csv
import json
from pathlib import Path

from .data import write_json


def generate_report(artifacts, output):
    output = Path(output)
    entries = []
    for path in sorted(Path(artifacts).rglob("metrics.json")):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        entry = {
            "run": str(path.parent.relative_to(artifacts)), "task": metrics["task"],
            "data_origin": metrics["data_origin"], "primary_metric": metrics["primary_metric"],
            "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
            "majority_primary": metrics["majority_baseline"][metrics["primary_metric"]],
            "train_seconds": metrics["train_seconds"],
            "batch_average_ms_per_sample": metrics["batch_average_ms_per_sample"],
            "train_sha256": json.loads((path.parent / "data_audit.json").read_text())["splits"]["train"]["sha256"],
            "dev_sha256": json.loads((path.parent / "data_audit.json").read_text())["splits"]["dev"]["sha256"],
        }
        entries.append(entry)
    if not entries:
        raise ValueError(f"{artifacts} 没有 metrics.json，请先训练")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)
    lines = [
        "# 实验结果（由实际运行生成）", "",
        "所有数值采用 0–1 标度。synthetic_demo 是模板化演示数据，不能作为 CBLUE 官方成绩或业务效果。",
        "user_provided_cblue_format 仅表示本地文件符合格式，数据来源仍需核对。", "",
        "| 实验 | 任务 | 数据来源标记 | Accuracy | Macro-F1 | 多数类主指标 | 训练秒数 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in entries:
        lines.append(f"| {row['run']} | {row['task']} | {row['data_origin']} | "
                     f"{row['accuracy']:.4f} | {row['macro_f1']:.4f} | "
                     f"{row['majority_primary']:.4f} | {row['train_seconds']:.2f} |")
    lines += ["", "比较时只使用相同任务、相同训练与验证 SHA256 的实验。不同数据来源和划分之间不能直接比较。",
              "模型选择使用 dev；该分数是开发集结果。测试集无公开标签，不报告测试分数。",
              "批量平均耗时不等于在线单请求延迟。详细配置、环境、分类指标、混淆矩阵和错误样本见每个实验目录。", ""]
    (output / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(output / "comparison.json", entries)
    return {"experiments": len(entries), "report": str(output / "comparison.md")}
