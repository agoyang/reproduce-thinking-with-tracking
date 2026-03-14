from __future__ import annotations

import base64
from pathlib import Path

def _encode_jpeg(frame) -> str:
    import cv2

    success, buffer = cv2.imencode(".jpg", frame)
    if not success:
        raise RuntimeError("Failed to encode a video frame as JPEG.")
    return base64.b64encode(buffer).decode("utf-8")


def _annotate_frame(frame, label: str):
    import cv2

    annotated = frame.copy()
    cv2.rectangle(annotated, (12, 12), (230, 72), (0, 0, 0), -1)
    cv2.putText(
        annotated,
        label,
        (24, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return annotated


def sample_video_frames(video_path: str | Path, total_frames: int, annotate: bool = False) -> list[str]:
    import cv2
    import numpy as np

    if total_frames <= 0:
        raise ValueError("total_frames must be a positive integer.")

    path = Path(video_path)
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise ValueError(f"Could not open video file: {path}")

    frames = []
    try:
        while True:
            success, frame = video.read()
            if not success:
                break
            frames.append(frame)
    finally:
        video.release()

    if not frames:
        raise ValueError(f"No frames were decoded from video: {path}")

    if total_frames == 1:
        indices = np.array([0], dtype=int)
    else:
        indices = np.linspace(0, len(frames) - 1, total_frames, dtype=int)

    encoded_frames: list[str] = []
    for order, frame_index in enumerate(indices, start=1):
        frame = frames[frame_index]
        if annotate:
            frame = _annotate_frame(frame, f"Frame {order}")
        encoded_frames.append(_encode_jpeg(frame))

    return encoded_frames
