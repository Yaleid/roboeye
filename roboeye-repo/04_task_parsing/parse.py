import csv
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path

import spacy

instructions_path = Path(__file__).resolve().parents[1] / "data" / "instructions.csv"
nlp = spacy.load("en_core_web_sm")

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
            verb == "pick"
            and any(
                child.dep_ == "prt" and child.lower_ == "up"
                for child in root.children
            )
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

records = []

with instructions_path.open(encoding="utf-8-sig", newline="") as file:
    for row in csv.DictReader(file):
        if row["no_task"].strip().lower() != "false":
            continue

        parsed = parse_instruction(row["language_instruction"])
        verb, object_name, task_group = (
            parsed if parsed is not None else (None, None, "needs_review")
        )
        records.append(
            {
                "episode_index": int(row["episode_index"]),
                "verb": verb,
                "object": object_name,
                "task_group": task_group,
            }
        )

if len({row["episode_index"] for row in records}) != len(records):
    raise ValueError("Duplicate episode_index in the task table")

schema = pa.schema([
    ("episode_index", pa.int64()),
    ("verb", pa.string()),
    ("object", pa.string()),
    ("task_group", pa.string()),
])
table = pa.Table.from_pylist(records, schema=schema)

output_path = Path(__file__).with_name("task_table.parquet")
pq.write_table(table, output_path)

review_count = sum(row["task_group"] == "needs_review" for row in records)
print(f"Saved {len(records)} rows to {output_path}")
print(f"Needs review: {review_count}")