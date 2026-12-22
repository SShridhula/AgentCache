from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import List

import cv2
from PIL import Image


@dataclass
class FrameData:
    frame_id: int
    timestamp_sec: float
    image: Image.Image


def compute_video_hash(video_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Fast deterministic hash using file size + first/last 1MB chunks."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")

    file_size = path.stat().st_size
    hasher = hashlib.sha256()
    hasher.update(str(file_size).encode("utf-8"))

    with path.open("rb") as f:
        hasher.update(f.read(chunk_size))
        if file_size > chunk_size:
            f.seek(max(0, file_size - chunk_size))
            hasher.update(f.read(chunk_size))

    return hasher.hexdigest()[:16]


def extract_frames(
    video_path: str | Path,
    sample_fps: float = 1.0,
    max_frames: int = 120,
) -> List[FrameData]:
    """Extract RGB frames from a video at a target sampling rate (FPS)."""
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS)
    if native_fps <= 0:
        native_fps = 30.0

    frame_step = max(1, int(round(native_fps / max(sample_fps, 0.1))))
    frames: List[FrameData] = []
    raw_idx = 0

    try:
        while len(frames) < max_frames:
            ret, bgr_frame = cap.read()
            if not ret:
                break

            if raw_idx % frame_step == 0:
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb_frame)
                timestamp = round(raw_idx / native_fps, 2)
                frames.append(
                    FrameData(
                        frame_id=len(frames),
                        timestamp_sec=timestamp,
                        image=pil_img,
                    )
                )
            raw_idx += 1
    finally:
        cap.release()

    return frames