from __future__ import annotations

from typing import Sequence


PLAIN_SYSTEM_PROMPT = "You are an expert in understanding dynamics of objects."
BBOX_TRACKING_SYSTEM_PROMPT = (
    "You are an expert in understanding dynamics of objects, tracking entities across time, "
    "and localizing them with per-frame bounding boxes."
)


def build_choice_mapping(options: Sequence[str]) -> tuple[list[str], dict[str, str]]:
    all_choices = [chr(65 + idx) for idx in range(len(options))]
    index2ans = {choice: option for choice, option in zip(all_choices, options)}
    return all_choices, index2ans


def build_plain_prompt(
    question: str, options: Sequence[str], num_frames: int
) -> tuple[str, str, list[str], dict[str, str]]:
    all_choices, index2ans = build_choice_mapping(options)
    prompt = f"""You will be provided with {num_frames} separate frames uniformly sampled from a video. The frames are shown in chronological order.

Analyze the frames and answer the multiple-choice question about the video.
Use only the visual evidence from the provided frames. Do not rely on outside knowledge.

<question>
{question}
</question>

<options>
{index2ans}
</options>

If the frames are not fully sufficient, make the best-supported guess.
At the end, output exactly one line:
Answer: <single letter>
"""
    return PLAIN_SYSTEM_PROMPT, prompt, all_choices, index2ans


def build_tracking_bbox_prompt(
    question: str, options: Sequence[str], num_frames: int
) -> tuple[str, str, list[str], dict[str, str]]:
    all_choices, index2ans = build_choice_mapping(options)
    prompt = f"""You will be provided with {num_frames} numbered frames uniformly sampled from a video in chronological order.

You must reason with explicit tracking.
1. Identify the single moving target or camera-dependent region that is most relevant to the question.
2. For every frame, estimate one bounding box for that target using a 0-1000 coordinate system:
   [x1, y1, x2, y2], where (0, 0) is the top-left and (1000, 1000) is the bottom-right.
3. Keep the same target identity across all frames.
4. Use the target's trajectory from these per-frame boxes to infer the motion pattern, count, rotation, or other temporal property needed for the answer.

If the target is not visible in a frame, write `null` for that frame.
Use only the provided frames.

<question>
{question}
</question>

<options>
{index2ans}
</options>

If the evidence is incomplete, make the best-supported guess.
Return your response in exactly this format:
Target: <short description>
Boxes:
- Frame 1: [x1, y1, x2, y2] or null
- Frame 2: ...
Trajectory: <short trajectory summary based on the boxes>
Reasoning: <brief reasoning from trajectory to answer>
Answer: <single letter>
"""
    return BBOX_TRACKING_SYSTEM_PROMPT, prompt, all_choices, index2ans
