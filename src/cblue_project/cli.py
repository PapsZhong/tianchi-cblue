import argparse
import json
import sys

from .tasks import TASKS


def parser():
    root = argparse.ArgumentParser(description="CBLUE 医疗搜索实习项目")
    commands = root.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo-data", help="生成明确标注的合成演示数据")
    demo.add_argument("--output", default="data/demo")
    download = commands.add_parser("download-data", help="下载并校验 PaddleNLP 官方仓库列出的公开镜像")
    download.add_argument("--output", default="data/raw")
    download.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    ingest = commands.add_parser("import-data", help="从官方 ZIP/目录导入本地数据，不执行登录")
    ingest.add_argument("--source", required=True)
    ingest.add_argument("--output", default="data/raw")
    audit = commands.add_parser("audit", help="校验字段、标签、数据指纹和跨划分重复")
    audit.add_argument("--data", required=True)
    audit.add_argument("--task", choices=TASKS, required=True)
    audit.add_argument("--output")
    train = commands.add_parser("train", help="训练并在官方 dev 划分评估")
    train.add_argument("--data", required=True)
    train.add_argument("--task", choices=TASKS, required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--backend", choices=["svm", "transformer"], default="svm")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--c", type=float, default=1.0)
    train.add_argument("--ngram-max", type=int, choices=[1, 2, 3], default=3)
    train.add_argument("--no-interactions", action="store_true")
    train.add_argument("--balanced", action="store_true")
    train.add_argument("--model-name", default="hfl/chinese-macbert-base")
    train.add_argument("--model-revision", help="固定 Hugging Face 模型提交版本")
    train.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    train.add_argument("--log-steps", type=int, default=100)
    train.add_argument("--epochs", type=int, default=3)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--learning-rate", type=float, default=2e-5)
    train.add_argument("--max-length", type=int, default=128)
    train.add_argument("--accumulation-steps", type=int, default=1)
    train.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    train.add_argument("--patience", type=int, default=2)
    pred = commands.add_parser("predict", help="保留原始字段并导出规范预测 JSON")
    pred.add_argument("--model-dir", required=True)
    pred.add_argument("--input", required=True)
    pred.add_argument("--output", required=True)
    pred.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    check = commands.add_parser("check", help="检查预测 ID、字段、顺序和标签")
    check.add_argument("--raw", required=True)
    check.add_argument("--prediction", required=True)
    check.add_argument("--task", choices=TASKS, required=True)
    serve = commands.add_parser("serve", help="启动本地 API，浏览器访问 /docs")
    serve.add_argument("--model-dir", required=True)
    serve.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    report = commands.add_parser("report", help="从真实 metrics.json 汇总实验")
    report.add_argument("--artifacts", required=True)
    report.add_argument("--output", default="reports")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "demo-data":
            from .demo import make_demo
            manifest = make_demo(args.output)
            result = {"data_origin": manifest["data_origin"], "files": len(manifest["files"]),
                      "output": args.output, "note": manifest["note"]}
        elif args.command == "download-data":
            from .download import download_data
            result = download_data(args.output, args.tasks)
        elif args.command == "import-data":
            from .data import import_dataset
            result = import_dataset(args.source, args.output)
        elif args.command == "audit":
            from .data import audit_dataset, write_json
            result = audit_dataset(args.data, args.task)
            if args.output:
                write_json(args.output, result)
        elif args.command == "train":
            if args.c <= 0:
                raise ValueError("C 必须大于 0")
            if args.backend == "svm":
                from .baseline import train_baseline
                metrics = train_baseline(args.data, args.task, args.output, c=args.c,
                                         ngram_max=args.ngram_max, interactions=not args.no_interactions,
                                         balanced=args.balanced, seed=args.seed)
            else:
                from .neural import train_neural
                metrics = train_neural(
                    args.data, args.task, args.output, model_name=args.model_name,
                    epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
                    max_length=args.max_length, accumulation_steps=args.accumulation_steps,
                    seed=args.seed, device=args.device, patience=args.patience,
                    model_revision=args.model_revision, precision=args.precision, log_steps=args.log_steps,
                )
            result = {k: metrics[k] for k in ("task", "data_origin", "accuracy", "macro_f1", "primary_metric")}
            result["output"] = args.output
        elif args.command == "predict":
            from .predict import predict_file
            result = predict_file(args.model_dir, args.input, args.output, args.device)
        elif args.command == "check":
            from .predict import check_submission
            result = check_submission(args.raw, args.prediction, args.task)
        elif args.command == "serve":
            import uvicorn
            from .api import create_app
            uvicorn.run(create_app(args.model_dir, args.device), host=args.host, port=args.port)
            return
        else:
            from .report import generate_report
            result = generate_report(args.artifacts, args.output)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    return 0
