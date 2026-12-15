"""新数据 (Cosmos, 6 栋新楼) 的任务大类, 口径和原数据一致 (make_task_family.py)。
- 动词: 优先用 Lingwei 的 spaCy 解析函数 (下面原样复制自 04_task_parsing/parse.py); 环境里没有 spaCy 时, 全部退回指令第一个词。
- 合并表 FAMILY 与 make_task_family.py 完全相同 (复制); 不在表里的动词: 若原数据里它单独成了一类 (如 use) 就沿用, 否则归 other。
输入: data/manifest_cosmos.parquet (去掉 40 个桥接片段)
输出: data/task_family_cosmos.parquet: episode_index, task_group, verb, task_fine, source
用法: python scripts/make_task_family_cosmos.py"""
import os

import pandas as pd

RE = os.environ["RE"]
MIN_N = 20
FAMILY = {
    "pick-place": ["pick-place", "pick", "take", "remove", "get", "grab", "lift", "put", "place", "transfer", "insert",
                   "drop", "hand", "retrieve", "collect", "fetch", "bring", "return", "set", "throw", "load", "unload"],
    "move": ["move", "slide", "shift", "drag", "reposition", "relocate", "position", "align", "arrange", "straighten"],
    "push": ["push"],
    "pull": ["pull"],
    "open": ["open", "open+close", "unzip", "uncap", "unlock"],
    "close": ["close", "shut", "close+open", "zip", "cap", "lock"],
    "turn": ["turn", "rotate", "twist", "flip", "spin", "switch", "screw", "unscrew"],
    "press": ["press", "click", "tap", "hit"],
    "pour": ["pour", "empty", "fill", "scoop"],
    "fold": ["fold", "unfold", "roll", "unroll", "crumple"],
    "stack": ["stack", "unstack"],
    "wipe": ["wipe", "clean", "sweep", "brush", "scrub", "erase", "dust"],
    "hang": ["hang"],
    "cover": ["cover", "uncover"],
    "plug": ["plug", "unplug"],
}
V2F = {v: f for f, vs in FAMILY.items() for v in vs}

try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
    HAVE_SPACY = True
except Exception as e:  # noqa: BLE001
    print("没有 spaCy 或英文模型, 全部用指令第一个词:", repr(e)[:120])
    HAVE_SPACY = False

# ---- 以下原样复制自 Lingwei 的 04_task_parsing/parse.py ----
verb_map = {"put": "pick-place", "place": "pick-place", "shut": "close"}


def parse_instruction(instruction):
    doc = nlp(instruction)
    roots = [token for token in doc if token.dep_ == "ROOT"]
    if len(roots) != 1:
        return None

    def direct_object(verb_token):
        return next(
            (child for child in verb_token.children if child.dep_ in {"dobj", "obj"}),
            None,
        )

    root = roots[0]
    verb = root.lemma_.lower()
    target = direct_object(root)

    other_actions = [
        token
        for token in doc
        if token.pos_ == "VERB"
        and token.dep_ in {"conj", "xcomp", "advcl", "ccomp", "parataxis", "dep"}
    ]

    if other_actions:
        if len(other_actions) != 1:
            return None

        second = other_actions[0]
        if second.dep_ != "conj" or second.head != root:
            return None

        second_verb = second.lemma_.lower()
        second_target = direct_object(second)

        if {verb, second_verb} == {"open", "close"} and target is None:
            verb = f"{verb}+{second_verb}"
            target = second_target
        elif (
            verb in {"pick", "take", "get", "remove", "move"}
            and second_verb in {"put", "place"}
            and second_target is not None
            and second_target.lower_ in {"it", "them"}
        ):
            verb = "pick-place"
        else:
            return None
    elif root.pos_ != "VERB":
        return None

    if target is None or target.pos_ == "PRON":
        return None

    if target.lemma_.lower() in {"spoonful", "handful"}:
        of_phrase = next(
            (
                child for child in target.children
                if child.dep_ == "prep" and child.lower_ == "of"
            ),
            None,
        )
        if of_phrase is not None:
            target = next(
                (child for child in of_phrase.children if child.dep_ == "pobj"),
                target,
            )

    compounds = [
        child.lemma_.lower()
        for child in target.lefts
        if child.dep_ == "compound"
    ]
    object_name = " ".join([*compounds, target.lemma_.lower()])
    verb = verb_map.get(verb, verb)
    return verb, object_name, f"{verb} {object_name}"
# ---- 复制结束 ----

m = pd.read_parquet(f"{RE}/data/manifest_cosmos.parquet")
m = m[m["source"] != "bridge"][["episode_index", "language_instruction"]].copy()
first = m["language_instruction"].fillna("").str.lower().str.extract(r"^\s*([a-z]+)")[0]
verbs, fine, src = [], [], []
for ins, fw in zip(m["language_instruction"].fillna(""), first):
    p = parse_instruction(ins) if HAVE_SPACY and ins else None
    if p:
        verbs.append(p[0]); fine.append(p[2]); src.append("lingwei")
    else:
        verbs.append(fw); fine.append("needs_review"); src.append("first_word")
m["verb"] = [str(v).lower() if v is not None else None for v in verbs]
m["task_fine"], m["source"] = fine, src
old = set(pd.read_parquet(f"{RE}/data/task_family.parquet")["task_group"])
m["task_group"] = m["verb"].map(V2F)
m.loc[m["task_group"].isna(), "task_group"] = m.loc[m["task_group"].isna(), "verb"].map(lambda v: v if v in old else "other")
out = m[["episode_index", "task_group", "verb", "task_fine", "source"]]
out.to_parquet(f"{RE}/data/task_family_cosmos.parquet", index=False)
print(f"片段 {len(out)} | 来源 {out['source'].value_counts().to_dict()}")
print(out["task_group"].value_counts().to_string())
