from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    name: str
    fields: tuple[str, ...]
    labels: tuple[str, ...]
    metric: str
    description: str

    @property
    def pair(self):
        return len(self.fields) == 2


TASKS = {
    "qic": Task(
        "KUAKE-QIC", ("query",),
        ("疾病表述", "指标解读", "医疗费用", "治疗方案", "功效作用", "病情诊断",
         "其他", "注意事项", "病因分析", "就医建议", "后果表述"),
        "accuracy", "医疗搜索意图识别（11 类）",
    ),
    "qtr": Task("KUAKE-QTR", ("query", "title"), ("0", "1", "2", "3"),
                "accuracy", "查询与标题相关性（4 类）"),
    "qqr": Task("KUAKE-QQR", ("query1", "query2"), ("0", "1", "2"),
                "accuracy", "查询与查询相关性（3 类，有方向性）"),
    "sts": Task("CHIP-STS", ("text1", "text2"), ("0", "1"),
                "macro_f1", "医学问句语义匹配（2 类）"),
    # Label spellings/order from the pinned CBLUE format_checker_CTC.py.
    "ctc": Task("CHIP-CTC", ("text",), (
        "Disease", "Symptom", "Sign", "Pregnancy-related Activity", "Neoplasm Status",
        "Non-Neoplasm Disease Stage", "Allergy Intolerance", "Organ or Tissue Status",
        "Life Expectancy", "Oral related", "Pharmaceutical Substance or Drug", "Therapy or Surgery",
        "Device", "Nursing", "Diagnostic", "Laboratory Examinations", "Risk Assessment",
        "Receptor Status", "Age", "Special Patient Characteristic", "Literacy", "Gender",
        "Education", "Address", "Ethnicity", "Consent", "Enrollment in other studies",
        "Researcher Decision", "Capacity", "Ethical Audit", "Compliance with Protocol",
        "Addictive Behavior", "Bedtime", "Exercise", "Diet", "Alcohol Consumer",
        "Sexual related", "Smoking Status", "Blood Donation", "Encounter", "Disabilities",
        "Healthy", "Data Accessible", "Multiple",
    ), "macro_f1", "临床试验筛选标准分类（44 类）"),
}

# Flattened views used by the expansion pipeline. Keep the original download,
# CLI and submission defaults restricted to TASKS for backwards compatibility.
EXPANSION_TASKS = {
    "dac": Task("IMCS-V2-DAC-flat", ("utterance", "context"), (
        "Request-Symptom", "Inform-Symptom", "Request-Etiology", "Inform-Etiology",
        "Request-Basic_Information", "Inform-Basic_Information",
        "Request-Existing_Examination_and_Treatment", "Inform-Existing_Examination_and_Treatment",
        "Request-Drug_Recommendation", "Inform-Drug_Recommendation",
        "Request-Medical_Advice", "Inform-Medical_Advice",
        "Request-Precautions", "Inform-Precautions", "Diagnose", "Other",
    ), "accuracy", "医疗对话行为分类（16 类；原对话划分保持不变）"),
    "cdn_rerank": Task("CHIP-CDN-rerank-flat", ("text", "candidate"),
                       ("0", "1"), "macro_f1", "诊断归一化候选相关性重排"),
}


def get_task(key: str) -> Task:
    try:
        return (TASKS | EXPANSION_TASKS)[key.lower()]
    except KeyError as exc:
        raise ValueError(f"未知任务 {key!r}，支持 {', '.join(TASKS | EXPANSION_TASKS)}") from exc
