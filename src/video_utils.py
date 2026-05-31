"""Video IO helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass(frozen=True)
class VideoMetadata:
    width: int
    height: int
    fps: float
    frame_count: int


def open_video(video_path: Path) -> cv2.VideoCapture:
    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {video_path}")
    return capture


def read_video_metadata(capture: cv2.VideoCapture) -> VideoMetadata:
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    if width <= 0 or height <= 0:
        raise RuntimeError("Could not read a valid video resolution.")
    if fps <= 0:
        fps = 30.0

    return VideoMetadata(width=width, height=height, fps=fps, frame_count=frame_count)


def create_video_writer(output_path: Path, metadata: VideoMetadata) -> cv2.VideoWriter:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    fourcc = cv2.VideoWriter_fourcc(*("mp4v" if suffix == ".mp4" else "XVID"))
    writer = cv2.VideoWriter(str(output_path), fourcc, metadata.fps, (metadata.width, metadata.height))

    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video writer: {output_path}")
    return writer
