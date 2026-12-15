"""条件标注的 prompt 和 JSON schema。改 prompt 时同时改 VERSION, 结果文件会带上版本号。
设计原则:
- 不给模型看语言指令: 静态条件与任务无关; 而且 DROID 失败样本没有指令, 给指令会泄漏成败标签。
- 选项少的字段 (光照/视角/杂乱/结果) 用固定选项 + unclear; 物体用开放取值, 要求列出全部物体。
- 每个选项都给可观察的定义, 减少主观判断。"""

VERSION = "v0"

PROMPT = """You are annotating one robot manipulation episode recorded by a fixed external camera.
You see 4 frames from the same episode in time order:
- Frame 1: the start, before the robot acts (use it for the scene and the objects).
- Frames 2-3: during the motion (the robot arm may hide some objects).
- Frame 4: the end (use it, compared with frame 1, for what changed).

Answer only from what is visible. If something cannot be determined, choose "unclear".

Field definitions:
- scene_type: the type of room.
- surface: the main surface the robot works on.
- lighting: "bright" = the work area is well lit; "moderate" = adequately lit but noticeably darker or partly shadowed; "dim" = the work area is dark and details are hard to see.
- lighting_issue: the main lighting problem on the work area, or "none".
- camera_height: "high" = looking down steeply at the work surface (about 45 degrees or more); "level" = at about the height of the surface or slightly above; "low" = below the surface.
- robot_base_in_image: where the base of the robot arm appears in the image.
- objects: list EVERY distinct movable object on or near the work surface in frame 1. Do not list the robot, walls, cabinets, appliances fixed in place, or the surface itself. For each object give a short common noun (singular, lowercase), its main color, and whether the robot moved it (compare frame 1 with frame 4).
- clutter: count the objects you listed: "clean" = 0-3, "moderate" = 4-8, "cluttered" = 9 or more.
- attempted_task: one short imperative sentence describing what the robot tried to do.
- outcome: "success" if frame 4 shows the attempted task completed; "failure" if it clearly was not; otherwise "unclear".
- other_notes: anything else about the recording conditions that could matter (for example a mirror, a reflective or transparent surface, a person in view). At most 20 words, or an empty string.

Return only the JSON object."""

SCHEMA = {
    "type": "object",
    "properties": {
        "scene_type": {"type": "string", "enum": [
            "kitchen", "office", "lab", "living_room", "bedroom", "bathroom", "dining_room",
            "laundry_room", "other", "unclear"]},
        "surface": {"type": "string", "enum": [
            "countertop", "table", "desk", "shelf", "sink", "floor", "bed", "other", "unclear"]},
        "lighting": {"type": "string", "enum": ["bright", "moderate", "dim", "unclear"]},
        "lighting_issue": {"type": "string", "enum": [
            "none", "strong_shadows", "glare_or_reflection", "backlit", "uneven", "unclear"]},
        "camera_height": {"type": "string", "enum": ["high", "level", "low", "unclear"]},
        "robot_base_in_image": {"type": "string", "enum": [
            "left", "right", "far_center", "near_center", "not_visible"]},
        "objects": {"type": "array", "maxItems": 25, "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "color": {"type": "string"},
                "moved_by_robot": {"type": "boolean"},
            },
            "required": ["name", "color", "moved_by_robot"],
            "additionalProperties": False,
        }},
        "clutter": {"type": "string", "enum": ["clean", "moderate", "cluttered", "unclear"]},
        "attempted_task": {"type": "string"},
        "outcome": {"type": "string", "enum": ["success", "failure", "unclear"]},
        "other_notes": {"type": "string"},
    },
    "required": ["scene_type", "surface", "lighting", "lighting_issue", "camera_height",
                 "robot_base_in_image", "objects", "clutter", "attempted_task", "outcome",
                 "other_notes"],
    "additionalProperties": False,
}

CLOSED_FIELDS = ["scene_type", "surface", "lighting", "lighting_issue", "camera_height",
                 "robot_base_in_image", "clutter", "outcome"]
