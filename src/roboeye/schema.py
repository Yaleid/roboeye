"""Condition fields, their levels, and label sources.

Every clip carries one label per (source, condition) in a column named ``<source>__<condition>``,
e.g. ``vlm_32b__lighting`` or ``objective__elevation``. Missing / unclear labels are NaN.
"""
from enum import Enum

# Ordered levels for each condition. The first level is the most common ("typical") one.
LEVELS = {
    "lighting": ["normal", "too_dark"],
    "table_appearance": ["plain_light", "plain_dark", "textured_or_patterned"],
    "distractors": ["few", "some", "many"],          # shown as "Clutter" in the UI
    "elevation": ["low", "typical", "high"],         # camera viewpoint
    "reach": ["near", "middle", "far"],              # distance of the target from the robot base
}
CONDITIONS = tuple(LEVELS)

# Geometry conditions always come from robot metadata (camera extrinsics, robot state):
# VLM answers for them were unreliable (Spearman 0.07 with camera pitch), see docs/ARCHITECTURE.md.
GEOMETRY = ("elevation", "reach")

# Label sources for the content conditions (lighting, table appearance, clutter).
TOOLS = {
    "vlm_32b": "Qwen3-VL-32B-Instruct-FP8, zero-shot (reference labeler)",
    "lora_4b": "Qwen3-VL-4B + LoRA distilled from 32B labels",
    "clip_centered": "CLIP ViT-L/14 text matching, mean-centered (baseline)",
}
METADATA_SOURCE = "objective"


class Category(str, Enum):
    """Verdict for a candidate gap (see gaps.compute_gaps)."""
    NOT_EXPLAINED_BY_SITE = "not_explained_by_site"  # still rare after adjusting for collection site
    SITE_CAUSED = "site_caused"                      # the sites doing this task lack the condition
    IMPLIED_BY_TASK = "implied_by_task"              # the task itself makes the combination rare
    NOT_ENOUGH_EVIDENCE = "not_enough_evidence"      # not significant after BH correction


# Combinations that are rare by the nature of the task (decided by hand, documented in docs/ARCHITECTURE.md).
TASK_INHERENT = {("distractors", "few", "stack")}


def label_column(condition: str, tool: str) -> str:
    """Column holding the label for ``condition`` when content conditions are labeled by ``tool``."""
    if condition not in LEVELS:
        raise ValueError(f"unknown condition {condition!r}; expected one of {list(LEVELS)}")
    if condition in GEOMETRY:
        return f"{METADATA_SOURCE}__{condition}"
    if tool not in TOOLS:
        raise ValueError(f"unknown tool {tool!r}; expected one of {list(TOOLS)}")
    return f"{tool}__{condition}"
