"""prompt 变体 (12/3; 12/4 加光照 L0-L2): 视角和远近在 v1 里没有信号, 每个变体只改一处, 用短 prompt 单独问一个字段。
每个变体: frames = 用哪些帧槽位; refs = 放在前面的参考图 (data/refs/); prompt; schema; to_score = 把输出变成
可以和客观指标比较的数 (档位 -> 0/1/2, 或直接用模型给的数字)。
光照 (静态, 看第 1 帧), 用人工盲看验证 (results/verify/verify_light.csv) 和最暗 5% 尾部来评:
  L0 v1 的定义原样 (含两句补充说明), 只问这一个字段
  L1 去掉两句补充说明 ("深色桌面/白色桌面 = 正常")  -> 检验补充说明是否让模型过于保守
  L2 L0 + 先写观察再判断
视角 (静态, 看第 1 帧):
  E0 v1 的定义原样, 只问这一个字段            -> 检验 "prompt 太长" 的假设
  E4 相对定义 (按 DROID 的常见角度定档)       -> 检验 "绝对标准太严" 的假设
  E3 相对定义 + 先写观察再判断                -> 检验 "先描述再判断" 是否有帮助
  E1 让模型估计俯视角 (度), 我们自己按阈值分档 -> 检验模型有没有排序能力
  E2 相对定义 + 3 张参考图                    -> 检验 "给例子" 能否校准边界
远近 (动态, 看 4 帧):
  R0 v1 的定义原样, 只问这一个字段 (连同目标物体)
  R3 R0 + 先写观察 (抓到目标时手臂的样子) 再判断
  R1 让模型估计抓取时目标离底座的水平距离 (厘米)
  R2 R0 + 3 张参考图 (抓取时刻: 近 / 常见 / 远)"""

HEAD = "You are looking at {what} from a robot manipulation episode recorded by a fixed external camera.\n\n"
ONE = "one frame (the start of the episode)"
FOUR = "4 frames in time order (frame 1 = start, frame 4 = end)"

ELEV_V1 = """camera_elevation: how steeply the camera looks down at the work surface.
"high_overhead" = looking steeply down; most of the surface is visible and you mainly see the tops of objects.
"oblique" = you see both the surface and the sides of objects.
"low_level" = the camera is at about the height of the surface; the surface itself is barely visible and you mainly see the sides of objects.
If you cannot tell, choose "unclear"."""

ELEV_REL = """camera_elevation: compare this camera with a typical tabletop robot camera, which looks down at the table at a moderate angle (about 20-35 degrees below horizontal).
"high_overhead" = clearly steeper than typical: the camera is high above the table, a large part of the table top is visible, and objects are seen noticeably from above.
"oblique" = a typical moderate angle.
"low_level" = clearly flatter than typical: the camera is close to the height of the table, the table top looks thin or compressed, and objects are seen mostly from the side.
If you cannot tell, choose "unclear"."""

REACH_V1 = """The TARGET OBJECT is the object the robot manipulates: the object whose position or state is different in the last frame compared with the first frame.
target_reach: how far the target object is from the robot. Judge by how much the arm has to extend to reach it (the base of the robot is often out of view).
"near_robot" = close to the robot; the arm stays clearly bent.
"middle" = in between.
"far_reach" = the arm has to stretch almost fully.
If there is no clear target object or you cannot tell, choose "unclear"."""

LIGHT_DEF = """lighting: how well the work area (the table and the objects on it) is lit. Ignore the walls and the background.
"too_dark" = large dark areas in the work area, so the edges or colors of objects are hard to see.
"normal" = objects in the work area are clearly visible, including ordinary shadows.{c1}
"too_bright_or_glare" = large washed-out (overexposed) white areas or strong reflections in which object details are lost.{c2}
If you cannot tell, choose "unclear"."""
LIGHT_V1 = LIGHT_DEF.format(c1=' A dark-colored table or background with clearly visible objects is "normal".',
                            c2=' A white surface on which objects are still clearly visible is "normal".')
LIGHT_NOCLAR = LIGHT_DEF.format(c1="", c2="")
L_ENUM = {"type": "string", "enum": ["too_dark", "normal", "too_bright_or_glare", "unclear"]}
L_ORD = {"too_dark": 0, "normal": 1, "too_bright_or_glare": 2}

E_ENUM = {"type": "string", "enum": ["high_overhead", "oblique", "low_level", "unclear"]}
R_ENUM = {"type": "string", "enum": ["near_robot", "middle", "far_reach", "unclear"]}
OBS = {"type": "string"}  # 长度靠 prompt 和 max_tokens 控制 (结构化解码不一定支持 maxLength)


def obj_schema(props, order):
    return {"type": "object", "properties": props, "required": order, "additionalProperties": False}


E_ORD = {"low_level": 0, "oblique": 1, "high_overhead": 2}
R_ORD = {"near_robot": 0, "middle": 1, "far_reach": 2}

VARIANTS = {
    # 光照 (静态, 看第 1 帧; 人工验证也以第 1 帧为准)
    "L0": dict(field="light", frames=[0], refs=[],
               prompt=HEAD.format(what=ONE) + LIGHT_V1 + "\n\nReturn only the JSON object.",
               schema=obj_schema({"lighting": L_ENUM}, ["lighting"]),
               to_score=lambda p: L_ORD.get(p["lighting"])),
    "L1": dict(field="light", frames=[0], refs=[],
               prompt=HEAD.format(what=ONE) + LIGHT_NOCLAR + "\n\nReturn only the JSON object.",
               schema=obj_schema({"lighting": L_ENUM}, ["lighting"]),
               to_score=lambda p: L_ORD.get(p["lighting"])),
    "L2": dict(field="light", frames=[0], refs=[],
               prompt=HEAD.format(what=ONE) + "First write a short observation (at most 25 words): which parts of the "
               "work area are dark or washed out, and whether the edges and colors of the objects are visible. "
               "Then answer.\n\n" + LIGHT_V1 + "\n\nReturn only the JSON object.",
               schema=obj_schema({"observation": OBS, "lighting": L_ENUM}, ["observation", "lighting"]),
               to_score=lambda p: L_ORD.get(p["lighting"])),
    "E0": dict(field="elev", frames=[0], refs=[],
               prompt=HEAD.format(what=ONE) + ELEV_V1 + "\n\nReturn only the JSON object.",
               schema=obj_schema({"camera_elevation": E_ENUM}, ["camera_elevation"]),
               to_score=lambda p: E_ORD.get(p["camera_elevation"])),
    "E4": dict(field="elev", frames=[0], refs=[],
               prompt=HEAD.format(what=ONE) + ELEV_REL + "\n\nReturn only the JSON object.",
               schema=obj_schema({"camera_elevation": E_ENUM}, ["camera_elevation"]),
               to_score=lambda p: E_ORD.get(p["camera_elevation"])),
    "E3": dict(field="elev", frames=[0], refs=[],
               prompt=HEAD.format(what=ONE) + "First write a short observation (at most 25 words): how much of the "
               "table top is visible, and whether you see the objects mostly from above or from the side. "
               "Then answer.\n\n" + ELEV_REL + "\n\nReturn only the JSON object.",
               schema=obj_schema({"observation": OBS, "camera_elevation": E_ENUM}, ["observation", "camera_elevation"]),
               to_score=lambda p: E_ORD.get(p["camera_elevation"])),
    "E1": dict(field="elev", frames=[0], refs=[],
               prompt=HEAD.format(what=ONE) + "Estimate how many degrees the camera's viewing direction points below "
               "the horizontal: 0 = looking straight ahead horizontally, 90 = looking straight down. Typical tabletop "
               "robot cameras are between 10 and 45 degrees. Give your best integer estimate.\n\nReturn only the JSON object.",
               schema=obj_schema({"pitch_deg": {"type": "integer"}}, ["pitch_deg"]),
               to_score=lambda p: p["pitch_deg"]),
    "E2": dict(field="elev", frames=[0], refs=["elev_high", "elev_mid", "elev_low"],
               prompt="The first three images are references from other episodes: reference 1 = high_overhead, "
               "reference 2 = oblique (typical), reference 3 = low_level. The last image is the start of the episode "
               "to label. Compare its camera angle with the references.\n\n" + ELEV_REL + "\n\nReturn only the JSON object.",
               schema=obj_schema({"camera_elevation": E_ENUM}, ["camera_elevation"]),
               to_score=lambda p: E_ORD.get(p["camera_elevation"])),
    "R0": dict(field="reach", frames=[0, 1, 2, 3], refs=[],
               prompt=HEAD.format(what=FOUR) + REACH_V1 + "\n\nReturn only the JSON object.",
               schema=obj_schema({"target_object": {"type": "string"}, "target_reach": R_ENUM},
                                 ["target_object", "target_reach"]),
               to_score=lambda p: R_ORD.get(p["target_reach"])),
    "R3": dict(field="reach", frames=[0, 1, 2, 3], refs=[],
               prompt=HEAD.format(what=FOUR) + "First name the target object and write a short observation (at most "
               "25 words) of what the arm looks like when the gripper reaches it: clearly bent, half extended, or "
               "almost straight. Then answer.\n\n" + REACH_V1 + "\n\nReturn only the JSON object.",
               schema=obj_schema({"target_object": {"type": "string"}, "observation": OBS, "target_reach": R_ENUM},
                                 ["target_object", "observation", "target_reach"]),
               to_score=lambda p: R_ORD.get(p["target_reach"])),
    "R1": dict(field="reach", frames=[0, 1, 2, 3], refs=[],
               prompt=HEAD.format(what=FOUR) + "The TARGET OBJECT is the object the robot manipulates: the object whose "
               "position or state is different in the last frame compared with the first frame. Estimate the horizontal "
               "distance, in centimeters, from the base of the robot arm (where it is mounted) to the target object at "
               "the moment the gripper grasps it. A typical value for this kind of robot is 40-80 cm; the arm cannot "
               "reach much beyond 85 cm. Give your best integer estimate.\n\nReturn only the JSON object.",
               schema=obj_schema({"target_object": {"type": "string"},
                                  "distance_cm": {"type": "integer"}},
                                 ["target_object", "distance_cm"]),
               to_score=lambda p: p["distance_cm"]),
    "R2": dict(field="reach", frames=[0, 1, 2, 3], refs=["reach_low", "reach_mid", "reach_high"],
               prompt="The first three images are references from other episodes, each showing the moment the gripper "
               "reaches its target: reference 1 = near_robot, reference 2 = middle, reference 3 = far_reach. The next 4 "
               "images are frames of the episode to label, in time order (start to end). Compare how far the arm "
               "extends with the references.\n\n" + REACH_V1 + "\n\nReturn only the JSON object.",
               schema=obj_schema({"target_object": {"type": "string"}, "target_reach": R_ENUM},
                                 ["target_object", "target_reach"]),
               to_score=lambda p: R_ORD.get(p["target_reach"])),
}
