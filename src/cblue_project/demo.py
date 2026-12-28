"""Self-authored synthetic fixtures: ONLY for pipeline verification, never benchmark scores."""
from pathlib import Path

from .data import sha256, split_path, write_json
from .tasks import TASKS


TOPICS = {
    "train": ["高血压", "糖尿病", "胃炎", "鼻炎", "肺炎", "偏头痛", "关节炎", "湿疹",
              "结膜炎", "贫血", "咽炎", "肠炎", "胆囊炎", "中耳炎", "失眠", "哮喘"],
    "dev": ["皮炎", "支气管炎", "胃溃疡", "腱鞘炎"],
    "test": ["扁桃体炎", "口腔溃疡", "肩周炎", "甲状腺炎"],
}
TEMPLATES = {
    "疾病表述": ["{t}是什么疾病", "什么叫{t}", "介绍一下{t}的含义"],
    "指标解读": ["{t}检查结果怎么看", "{t}化验指标偏高代表什么", "{t}的检查数值如何解读"],
    "医疗费用": ["{t}检查大概多少钱", "治疗{t}的费用多少", "{t}住院要花多少钱"],
    "治疗方案": ["{t}怎么治疗", "{t}有哪些治疗方法", "如何治疗{t}"],
    "功效作用": ["用于{t}的药有什么作用", "{t}用药的功效是什么", "这个药对{t}有什么功效"],
    "病情诊断": ["这些症状是不是{t}", "怎样判断是不是{t}", "我这种情况可能是{t}吗"],
    "其他": ["关于{t}的论文在哪里搜索", "{t}这个词有几个字", "请帮我搜索{t}相关新闻"],
    "注意事项": ["{t}日常要注意什么", "{t}患者有什么饮食禁忌", "{t}有哪些注意事项"],
    "病因分析": ["{t}是什么原因引起的", "为什么会得{t}", "{t}的病因是什么"],
    "就医建议": ["{t}应该挂什么科", "{t}去哪个科室就诊", "看{t}该选什么科室"],
    "后果表述": ["{t}不治疗会有什么后果", "{t}会导致哪些并发症", "{t}会引起什么危害"],
}


def make_demo(root):
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"演示数据目录必须为空：{root}")
    files = {}
    for key, task in TASKS.items():
        for split, topics in TOPICS.items():
            rows = []
            for i, topic in enumerate(topics):
                if key == "qic":
                    for label, templates in TEMPLATES.items():
                        for template in templates:
                            rows.append({"query": template.format(t=topic), "label": label})
                elif key == "ctc":
                    rows.extend([
                        {"text": f"合成示例：患有{topic}的受试者", "label": "Disease"},
                        {"text": f"合成示例：{topic}研究的年龄至少十八岁", "label": "Age"},
                    ])
                else:
                    # These numeric grades are illustrative fixtures, not official annotations.
                    other = topics[(i + 1) % len(topics)]
                    triples = {
                        "qtr": [
                            (f"{topic}怎么治疗", f"{other}检查收费标准", "0"),
                            (f"{topic}怎么治疗", f"{topic}常见症状介绍", "1"),
                            (f"{topic}怎么治疗", f"{topic}的病因和治疗方法介绍", "2"),
                            (f"{topic}怎么治疗", f"{topic}怎么治疗", "3"),
                        ],
                        "qqr": [
                            (f"{topic}怎么治疗", f"{other}如何检查", "0"),
                            (f"{topic}的症状和治疗", f"{topic}的治疗", "1"),
                            (f"{topic}怎么治疗", f"如何治疗{topic}", "2"),
                        ],
                        "sts": [
                            (f"{topic}怎么治疗", f"{topic}检查要多少钱", "0"),
                            (f"{topic}是什么原因引起的", f"{other}挂什么科", "0"),
                            (f"{topic}怎么治疗", f"如何治疗{topic}", "1"),
                            (f"{topic}是什么原因引起的", f"为什么会得{topic}", "1"),
                        ],
                    }[key]
                    for a, b, label in triples:
                        row = dict(zip(task.fields, (a, b)))
                        row["label"] = label
                        if key == "sts":
                            row["category"] = "synthetic_fixture"
                        rows.append(row)
            for i, row in enumerate(rows):
                row["id"] = f"demo-{key}-{split}-{i:04d}"
                if split == "test":
                    row.pop("label")
            path = split_path(root, key, split)
            write_json(path, rows)
            files[str(path.relative_to(root))] = sha256(path)
    manifest = {
        "data_origin": "synthetic_demo", "files": files,
        "note": "项目自行编写的模板化演示数据，与官方数据无关。分数只能验证代码流程。",
    }
    write_json(root / "manifest.json", manifest)
    return manifest
