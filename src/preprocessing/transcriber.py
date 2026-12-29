"""Speech to text with timestamps, using faster-whisper.

faster-whisper runs OpenAI's Whisper weights on the CTranslate2 engine. Audio
is decoded from .mp4/.wav/.m4a with PyAV (load_audio), so no ffmpeg install is
needed. The Silero VAD filter skips silent parts before Whisper sees them, so
silence is not transcribed into made-up words.
"""

from dataclasses import asdict, dataclass

import torch
from faster_whisper import WhisperModel

from .media_probe import SAMPLE_RATE, load_audio


@dataclass
class TranscriptSegment:
    segment_id: int
    start_sec: float
    end_sec: float
    text: str


def segments_to_dicts(segments):
    return [asdict(s) for s in segments]


def segments_from_dicts(rows):
    return [TranscriptSegment(**row) for row in rows]


class Transcriber:

    def __init__(
        self,
        model_size="base",
        device="auto",
        compute_type="auto",
        beam_size=1,
        vad_filter=True,
        language=None,
    ):
        if device == "auto":
            # CTranslate2 has no Apple GPU (mps) backend, so Macs use the CPU
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if compute_type == "auto":
            # int8 weights are about 4x smaller and faster on CPU with little
            # accuracy loss; GPUs run float16 natively
            compute_type = "float16" if device == "cuda" else "int8"

        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self.language = language  # None = let Whisper detect it

        try:
            self.model = WhisperModel(
                model_size, device=device, compute_type=compute_type
            )
        except (RuntimeError, ValueError) as exc:
            if device != "cuda":
                raise
            # CTranslate2's CUDA build needs matching cuBLAS/cuDNN libraries,
            # which some machines (e.g. Kaggle images) do not have
            print(f"Whisper could not start on CUDA ({exc}); using CPU int8.")
            self.device, self.compute_type = "cpu", "int8"
            self.model = WhisperModel(model_size, device="cpu", compute_type="int8")

    def settings(self):
        """Everything that changes the transcript, for the cache key."""
        return {
            "whisper_model": self.model_size,
            "beam_size": self.beam_size,
            "vad_filter": self.vad_filter,
            "language": self.language,
        }

    def transcribe(self, media_path):
        """Return (segments, detected_language). Empty list if no speech."""
        audio = load_audio(media_path)
        if len(audio) < SAMPLE_RATE // 10:
            # Under 0.1s of audio: nothing to transcribe
            return [], None

        segments, info = self.model.transcribe(
            audio,
            beam_size=self.beam_size,
            vad_filter=self.vad_filter,
            language=self.language,
        )

        # segments is a generator: Whisper only runs while it is consumed
        results = []
        for segment in segments:
            text = segment.text.strip()
            if text:
                results.append(
                    TranscriptSegment(
                        segment_id=len(results),
                        start_sec=round(segment.start, 2),
                        end_sec=round(segment.end, 2),
                        text=text,
                    )
                )

        return results, info.language
