# 天池 CBLUE 3.0 中文医疗 NLP

**Haopeng-v22-CDN** 在天池 CBLUE 3.0 的 19 项主指标上取得 **66.9876** 分。2026 年 11 月 25 日位列公开总榜第 1，12 月 28 日复核时位列第 2。

[天池公开榜](https://tianchi.aliyun.com/dataset/95414/hasRank) · [两次排名记录](results/leaderboard.json) · [19 项完整成绩](results/scores.json) · [诊断标准化实验](docs/CDN_V22_20261125.md)

Chinese medical NLP on the Tianchi CBLUE 3.0 benchmark. This repository includes training and evaluation code, a synthetic CPU demo, and per-task scores. The official data and model checkpoints are excluded.

## 哪一步带来了提升？

在诊断标准化任务中，同一条诊断可能对应多个标准词。v21 用 MacBERT 扩展候选，召回率提高了，但误报也增多。v22 用 LoRA 微调 BGE 重排模型，逐对判断原文与候选词是否匹配。只替换这一项预测，隐藏测试集上的 CHIP-CDN F1 就从 **64.6661** 提高到 **67.8034**，另外 18 项分数保持不变。

| 版本与实验 | 主要改动 | CHIP-CDN F1 | 19 项均分 |
| --- | --- | ---: | ---: |
| [v20 诊疗决策树](docs/TEXT2DT_TREE20.md) | 融合 Qwen3 与 Qwen2.5 的树结构预测 | 60.3779 | 65.9416 |
| [v21 诊断和对话](docs/RANK21_20261125.md) | 扩展标准词候选，更新症状识别、病历生成与问句相关性 | 64.6661 | 66.8224 |
| [v22 候选重排](docs/CDN_V22_20261125.md) | 用 BGE-reranker-v2-m3 筛选标准词 | 67.8034 | 66.9876 |

综合分是 19 个主指标的算术平均值。可在天池选择 CBLUE 3.0，查找 `Haopeng-v22-CDN`（scoreId `50161`）。[验证方案](results/cdn/protocol.json)和[开发集统计](results/cdn/metrics.json)保留了选择集与复核集的划分、精确率、召回率和配对重采样结果。

## 用 CPU 跑一个示例

在 Python 3.10–3.12 的新虚拟环境中执行以下命令。示例使用本地模板生成合成问句，用字符特征和线性 SVM 识别 11 类搜索意图，无需天池账号或预训练权重。

```bash
git clone https://github.com/PapsZhong/tianchi-cblue.git
cd tianchi-cblue
python -m pip install -e .
python -m cblue_project demo-data --output data/demo
python -m cblue_project train --data data/demo --task qic --backend svm --output artifacts/demo-qic
python -m cblue_project predict --model-dir artifacts/demo-qic --input data/demo/KUAKE-QIC/KUAKE-QIC_test.json --output artifacts/demo-qic/predictions.json
python -m cblue_project check --task qic --raw data/demo/KUAKE-QIC/KUAKE-QIC_test.json --prediction artifacts/demo-qic/predictions.json
```

最后一步应显示 `"valid": true` 和 `"count": 132`。示例只验证训练、预测和格式检查流程。重复运行时请使用新的输出目录。

## 从源码了解方法

| 想看什么 | 从这里开始 |
| --- | --- |
| 诊断标准化 | [MacBERT 召回](scripts/rank21_cdn.py) → [LoRA 重排和阈值选择](scripts/rank22_cdn.py) |
| 诊疗决策树 | [编解码](scripts/tree20_codec.py) → [训练](scripts/tree20_train.py) → [结构与节点投票](scripts/tree20_select.py) |
| 医患对话 | [症状识别](scripts/rank21_sr.py) · [病历生成](scripts/rank21_mrg.py) |
| 医疗检索 | [检索与评测](src/cblue_project/medical_retrieval.py) · [问句和标题相关性](scripts/rank21_qtr.py) |
| 测试与复现 | [运行环境和公开范围](docs/REPRODUCTION.md) · [测试用例](tests) |

官方语料请通过[天池 CBLUE 数据集](https://tianchi.aliyun.com/dataset/95414)获取。公开版不含原始医疗文本、逐条预测、历史提交包或模型权重。
