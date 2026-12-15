# Prompts

Exported from the code that produced the labels (`scripts/label_prompt_v1.py`, `scripts/prompt_variants.py`).
Decoding: vLLM structured output with the JSON schema below, temperature 0. Prompts were frozen before the 300 human labels were collected.

## Main prompt (v1, 4 frames): table appearance, clutter (and other fields)

Used with 4 frames at 5% / 35% / 65% / 95% of the clip, exterior_1_left camera. Only `table_appearance` and `distractors` (shown as "clutter") from this prompt are used in the gap analysis; its viewpoint and reach answers were found unreliable and replaced by robot metadata.

```text
You are annotating one robot manipulation episode recorded by a fixed external camera.
You see 4 frames from the same episode in time order. Frame 1 is the start, before the robot acts (use it for the scene and the objects). Frame 4 is the end (compare it with frame 1 to see what changed). Frames in between show the motion; the robot arm may hide some objects.

Answer only from what is visible. If something cannot be determined, choose "unclear".

The TARGET OBJECT is the object the robot manipulates: the object whose position or state is different in the last frame compared with the first frame.

Field definitions:
- scene_type: "kitchen" (including an office kitchenette or break room), "office_or_lab", "home_other" (living room, bedroom, bathroom, etc.), "other".
- lighting: how well the work area is lit.
  "too_dark" = large dark areas in the work area, so the edges or colors of objects are hard to see.
  "normal" = objects in the work area are clearly visible, including ordinary shadows. A dark-colored table or background with clearly visible objects is "normal".
  "too_bright_or_glare" = large washed-out (overexposed) white areas or strong reflections in which object details are lost. A white surface on which objects are still clearly visible is "normal".
- camera_elevation: how steeply the camera looks down at the work surface.
  "high_overhead" = looking steeply down; most of the surface is visible and you mainly see the tops of objects.
  "oblique" = you see both the surface and the sides of objects.
  "low_level" = the camera is at about the height of the surface; the surface itself is barely visible and you mainly see the sides of objects.
- table_appearance: the work surface. "plain_light" = plain white or light gray; "plain_dark" = plain black, dark gray or dark wood; "textured_or_patterned" = clear wood grain, marble, a tablecloth pattern, a grid, etc.
- objects: list EVERY distinct movable object on or near the work surface in the first frame. Do not list the robot, walls, cabinets, appliances fixed in place, or the surface itself. For each: a short common noun (singular, lowercase), its main color, its material ("ordinary", "transparent", "reflective" for shiny or metal, "deformable" for cloth, towels, bags), and whether the robot moved it (compare the first frame with the last frame).
- target_object: the name of the target object as written in objects, or "none" if no object clearly changed.
- target_reach: how far the target object is from the robot. Judge by how much the arm has to extend to reach it (the base of the robot is often out of view).
  "near_robot" = close to the robot; the arm stays clearly bent.
  "middle" = in between.
  "far_reach" = the arm has to stretch almost fully.
- target_placement: where the target object is at the start.
  "on_surface" = lying directly on the work surface.
  "in_container" = inside a bowl, pot, drawer, basket, box, sink or similar.
  "elevated" = on a shelf, in a raised cabinet, or on top of another object.
- distractors: the number of movable objects OTHER than the target object in the first frame (same rules as objects): "few" = 0-2, "some" = 3-6, "many" = 7 or more.
- attempted_task: one short imperative sentence describing what the robot tried to do.
- outcome: "success" if the last frame shows the attempted task completed; "failure" if it clearly was not; otherwise "unclear".
- other_notes: anything else about the recording conditions that could matter (for example a mirror, a transparent surface, a person in view). At most 20 words, or an empty string.

Return only the JSON object.
```

JSON schema:

```json
{
 "type": "object",
 "properties": {
  "scene_type": {
   "type": "string",
   "enum": [
    "kitchen",
    "office_or_lab",
    "home_other",
    "other",
    "unclear"
   ]
  },
  "lighting": {
   "type": "string",
   "enum": [
    "too_dark",
    "normal",
    "too_bright_or_glare",
    "unclear"
   ]
  },
  "camera_elevation": {
   "type": "string",
   "enum": [
    "high_overhead",
    "oblique",
    "low_level",
    "unclear"
   ]
  },
  "table_appearance": {
   "type": "string",
   "enum": [
    "plain_light",
    "plain_dark",
    "textured_or_patterned",
    "unclear"
   ]
  },
  "objects": {
   "type": "array",
   "maxItems": 25,
   "items": {
    "type": "object",
    "properties": {
     "name": {
      "type": "string"
     },
     "color": {
      "type": "string"
     },
     "material": {
      "type": "string",
      "enum": [
       "ordinary",
       "transparent",
       "reflective",
       "deformable"
      ]
     },
     "moved_by_robot": {
      "type": "boolean"
     }
    },
    "required": [
     "name",
     "color",
     "material",
     "moved_by_robot"
    ],
    "additionalProperties": false
   }
  },
  "target_object": {
   "type": "string"
  },
  "target_reach": {
   "type": "string",
   "enum": [
    "near_robot",
    "middle",
    "far_reach",
    "unclear"
   ]
  },
  "target_placement": {
   "type": "string",
   "enum": [
    "on_surface",
    "in_container",
    "elevated",
    "unclear"
   ]
  },
  "distractors": {
   "type": "string",
   "enum": [
    "few",
    "some",
    "many",
    "unclear"
   ]
  },
  "attempted_task": {
   "type": "string"
  },
  "outcome": {
   "type": "string",
   "enum": [
    "success",
    "failure",
    "unclear"
   ]
  },
  "other_notes": {
   "type": "string"
  }
 },
 "required": [
  "scene_type",
  "lighting",
  "camera_elevation",
  "table_appearance",
  "objects",
  "target_object",
  "target_reach",
  "target_placement",
  "distractors",
  "attempted_task",
  "outcome",
  "other_notes"
 ],
 "additionalProperties": false
}
```

## Lighting prompt (L2, 1 frame, "describe first, then judge")

Frame: the first one (5% into the clip). Lighting levels `too_bright_or_glare` are merged into `normal` (almost absent in DROID).

```text
You are looking at one frame (the start of the episode) from a robot manipulation episode recorded by a fixed external camera.

First write a short observation (at most 25 words): which parts of the work area are dark or washed out, and whether the edges and colors of the objects are visible. Then answer.

lighting: how well the work area (the table and the objects on it) is lit. Ignore the walls and the background.
"too_dark" = large dark areas in the work area, so the edges or colors of objects are hard to see.
"normal" = objects in the work area are clearly visible, including ordinary shadows. A dark-colored table or background with clearly visible objects is "normal".
"too_bright_or_glare" = large washed-out (overexposed) white areas or strong reflections in which object details are lost. A white surface on which objects are still clearly visible is "normal".
If you cannot tell, choose "unclear".

Return only the JSON object.
```

JSON schema:

```json
{
 "type": "object",
 "properties": {
  "observation": {
   "type": "string"
  },
  "lighting": {
   "type": "string",
   "enum": [
    "too_dark",
    "normal",
    "too_bright_or_glare",
    "unclear"
   ]
  }
 },
 "required": [
  "observation",
  "lighting"
 ],
 "additionalProperties": false
}
```
