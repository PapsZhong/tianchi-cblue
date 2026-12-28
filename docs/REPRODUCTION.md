# 运行环境与复现范围

[首页](../README.md)的 CPU 示例只需核心依赖。安装测试依赖后，可在仓库根目录用合成数据验证五个分类任务。

```bash
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_pipeline.py -k end_to_end_all_tasks
```

完整测试还会加载神经网络、LoRA 和 API 相关模块。建议在独立的 Python 3.12 环境运行。以下命令使用 CPU 也能执行离线测试。

```bash
python -m pip install -e ".[dev,api,neural,expansion,remaining,generation,instruction]" "transformers==4.57.6" "peft==0.17.1" "accelerate==1.10.1"
python -m pytest -q
```

仓库根目录的 `requirements-*.lock.txt` 记录历史实验环境，其中 CUDA 12.4 对应的 PyTorch 包需要匹配的安装源。训练脚本有显式的 CUDA 调用。

### 可选的 CMeIE-V2 格式检查

没有官方检查器时，测试套件会跳过一项文件名校验。要运行它，请从[天池数据页](https://tianchi.aliyun.com/dataset/95414)取得 `format_checker_20230510.zip`，将其中的 `format_checker.py` 和 `format_checker_CMeIE.py` 放在 `data/alltasks_20261030/official_checkers/` 下。

天池版本要求提交文件名为 `CMeIE-V2_test.jsonl`。[CBLUE GitHub 上的旧版脚本](https://github.com/CBLUEbenchmark/CBLUE/blob/6a2c54f6a69265a33181c752a5350277149b8883/format_checker/format_checker_CMeIE.py)要求 `CMeIE_test.jsonl`，会导致这项测试失败。原实验记录中天池版 `format_checker_CMeIE.py` 的 SHA-256 为 `6c028e1f063e3499122a4fe04061d80c8f72607a2d972c83efac1a0065f76fed`。

## 如何核对成绩

[分项成绩](../results/scores.json)保留每轮 19 个主指标的完整精度。运行以下命令可独立复算均分，无需加载模型。

```bash
python -c "import json; runs=json.load(open('results/scores.json', encoding='utf-8')); print({v: round(sum(r['metrics'].values())/19, 4) for v,r in runs.items()})"
```

预期输出为 `{'v20': 65.9416, 'v21': 66.8224, 'v22': 66.9876}`。榜单会更新，[排名记录](../results/leaderboard.json)中记录了两次查询时间和公开记录编号。

## 研究脚本需要哪些输入？

[天池数据集](https://tianchi.aliyun.com/dataset/95414)提供官方输入和评测工具。以 [v22](CDN_V22_20261125.md) 为例，先看 [v21 候选生成](../scripts/rank21_cdn.py) 的 `make_pools`，再看 [v22 重排](../scripts/rank22_cdn.py) 的 `fit`、`choose` 和 `run`。

- 官方 CHIP-CDN 文件放在 `data/top10_official_20261030/raw/CHIP-CDN/`，基座模型目录为 `models/chinese-macbert-base/` 和 `models/bge-reranker-v2-m3/`。
- 候选生成依赖词典、词面检索器、历史重排模型和 T5 候选。v22 复核还依赖 v21 的预测与候选缓存。历史提交包可能包含测试集原文，因此公开仓库不提供这些文件。
- 离线测试可验证组件行为与分数计算。仅凭本仓库无法原样重建线上提交。历史开发集曾用于多轮模型选择，泛化结果以天池隐藏测试为准。

## 公开版代码说明

三个旧脚本依赖的辅助模块未随原始实验代码归档。公开版补充了[同任务概率平均](../scripts/export_ensemble.py)、[因果关系模型加载](../scripts/ensemble_causal.py)和[决策树实体文本对齐](../scripts/export_text2dt_best.py)的实现。[单元测试](../tests/test_public_release.py)使用合成输入验证接口。文本对齐采用等长窗口和相似度阈值，历史实现的逐条输出一致性尚未验证。表中分数取自原始评测记录。
