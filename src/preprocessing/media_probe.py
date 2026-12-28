"""Find out which streams a media file has before choosing what to run.

A .mp4 can have video and audio, a silent .mp4 only video, and a .mp3/.wav/.m4a
only audio. The pipeline skips CLIP and SmolVLM when there is no video, and
skips Whisper when there is no audio. Only the file's headers are read.
"""

from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np


# Whisper (and most speech models) expect 16 kHz mono audio
SAMPLE_RATE = 16000


@dataclass
class MediaInfo:
    has_video: bool
    has_audio: bool
    duration_sec: float | None


def probe_media(path: str | Path) -> MediaInfo:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Media file not found: {path}")

    try:
        container = av.open(str(path))
    except av.error.FFmpegError as exc:
        raise ValueError(f"Not a readable audio or video file: {path}") from exc

    with container:
        # Album-art images in audio files show up as a one-frame "video" stream,
        # so a real video must have more than one frame (or an unknown count)
        has_video = any(
            stream.frames != 1 for stream in container.streams.video
        )
        has_audio = len(container.streams.audio) > 0

        # container.duration is in microseconds
        duration_sec = (
            container.duration / 1_000_000
            if container.duration is not None
            else None
        )

    return MediaInfo(
        has_video=has_video,
        has_audio=has_audio,
        duration_sec=duration_sec,
    )


def load_audio(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode the first audio stream to mono float32 samples in [-1, 1].

    faster-whisper has its own decoder, but it breaks on newer PyAV versions,
    so we decode here and pass Whisper the samples.
    """
    resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
    chunks = []

    with av.open(str(path)) as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))

    # Flush samples the resampler is still holding
    for resampled in resampler.resample(None):
        chunks.append(resampled.to_ndarray().reshape(-1))

    if not chunks:
        return np.zeros(0, dtype=np.float32)

    return np.concatenate(chunks).astype(np.float32) / 32768.0
