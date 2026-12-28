"""Lossless compact tree encodings for the official Text2DT triples and ordered binary branches."""

import json
from pathlib import Path

from cblue_project.instruction_extraction import TREE_RELATIONS, json_array, valid_tree
from cblue_project.data import sha256
from lead_evaluation import read

BASE = Path("submissions/cblue3_v19_grounded_20261120.zip")
BASE_SHA = "e34f1c34b35c5a4454f82b1e04c3210282121e4afad63af560d97b5474e41c09"
WORK = Path("artifacts/tree20_20261120")
REPORT = Path("artifacts/reports/tree20_20261120")
SOURCE = Path("data/alltasks_20261030/raw/Text2DT")
TAGS = {
    ("C", "null"): "若",
    ("C", "or"): "若任一",
    ("C", "and"): "若全部",
    ("D", "null"): "则",
    ("D", "or"): "则任选",
    ("D", "and"): "则并用",
}
ROLES = {v: k for k, v in TAGS.items()}
SYSTEM = "按标注规范从中文诊疗指南抽取二叉决策树。准确抄写原文实体，不补写常识。仅输出所要求的JSON。"
FACTS = "事实写为[关系,宾语]，默认主语为@前的患者标题；其他主语写为[主语,关系,宾语]。关系为临床表现、基本情况、治疗方案、治疗药物、禁用药物、用法用量。"
PROMPTS = {
    "nested": FACTS
    + '条件写为[标签,事实列表,满足子树,否则子树]，决策写为[标签,事实列表]。单个条件用若，多条用若任一或若全部；单个或空决策用则，多条用则任选或则并用。空决策为["则",[]]。',
    "inventory": FACTS
    + '输出[事实表,节点表]。事实表按宾语首次出现在原文正文的位置排序，从1编号；节点表按根、满足分支、否则分支的前序输出，每个节点为[标签,事实编号列表]。标签为若、若任一、若全部、则、则任选、则并用。空决策为["则",[]]。',
}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def title(text):
    return text.partition("@")[0]


def fact(text, triple):
    sub, relation, obj = triple
    return [relation, obj] if sub == title(text) else [sub, relation, obj]


def unpack(text, value):
    if not isinstance(value, list) or len(value) not in (2, 3):
        raise ValueError("Invalid fact fields")
    sub, relation, obj = ([title(text)] + value) if len(value) == 2 else value
    if (
        not all(isinstance(v, str) and v.strip() for v in (sub, relation, obj))
        or relation not in TREE_RELATIONS
    ):
        raise ValueError("Unknown relation or empty mention")
    return [sub, relation, obj]


def encode(row, mode):
    text, tree = row["text"], row["tree"]
    if not valid_tree(tree):
        raise ValueError("Invalid reference topology")
    nodes = [[TAGS[n["role"], n["logical_rel"]], [fact(text, t) for t in n["triples"]]] for n in tree]
    if mode == "nested":
        it = iter(nodes)

        def descend():
            tag, triples = next(it)
            return [tag, triples, descend(), descend()] if ROLES[tag][0] == "C" else [tag, triples]

        return compact(descend())
    if mode != "inventory":
        raise ValueError(mode)
    body = text.partition("@")[2]

    def position(f):
        pos = body.find(f[-1])
        return (pos if pos >= 0 else len(body), f)

    facts = sorted({tuple(f) for _, fs in nodes for f in fs}, key=position)
    by_fact = {f: i for i, f in enumerate(facts, 1)}
    return compact([facts, [[tag, [by_fact[tuple(f)] for f in fs]] for tag, fs in nodes]])


def decode(text, raw, mode):
    value = json_array(raw)
    nodes = []

    def add(tag, triples):
        if tag not in ROLES or not isinstance(triples, list):
            raise ValueError("Invalid node")
        role, logic = ROLES[tag]
        if len(triples) <= 1:
            logic = "null"
        if len(triples) > 1 and logic == "null":
            raise ValueError("Missing multi-triple logic")
        if role == "C" and not triples:
            raise ValueError("Empty condition")
        nodes.append({"role": role, "logical_rel": logic, "triples": triples})

    if mode == "nested":

        def visit(item):
            if not isinstance(item, list) or len(item) not in (2, 4) or item[0] not in ROLES:
                raise ValueError("Invalid branch")
            tag, fs = item[:2]
            if not isinstance(fs, list) or len(item) != (4 if ROLES[tag][0] == "C" else 2):
                raise ValueError("Branch arity mismatch")
            add(tag, [unpack(text, f) for f in fs])
            for child in item[2:]:
                visit(child)

        visit(value)
    elif mode == "inventory":
        if len(value) != 2 or not all(isinstance(v, list) for v in value):
            raise ValueError("Invalid inventory")
        facts = [unpack(text, fs) for fs in value[0]]
        for tag, indices in value[1]:
            if not isinstance(indices, list) or any(
                type(i) is not int or not 1 <= i <= len(facts) for i in indices
            ):
                raise ValueError("Invalid fact reference")
            add(tag, [facts[i - 1] for i in indices])
    else:
        raise ValueError(mode)
    if not valid_tree(nodes) or len(nodes) > 63:
        raise ValueError("Invalid tree")
    return {"text": text, "tree": nodes}


def original(split):
    import zipfile

    if sha256(BASE) != BASE_SHA:
        raise ValueError("Wrong evaluated v19 base")
    if split == "dev":
        return read(Path("artifacts/refine_20261120/tree_dev_baseline.json"))
    with zipfile.ZipFile(BASE) as archive:
        return json.loads(archive.read("Text2DT_test.json"))
