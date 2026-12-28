"""Disk cache for Whisper transcripts and their search index.

Two levels, because they depend on different settings:
  transcript: media file hash + Whisper settings   -> segments.json
  index:      transcript + chunking + text model   -> index.faiss, chunks.json
Changing the chunk size or text model rebuilds the index from the stored
transcript without running Whisper again.
"""

import hashlib
import json
import shutil
from pathlib import Path

from src.preprocessing.transcriber import segments_from_dicts, segments_to_dicts
from src.preprocessing.transcript_index import TranscriptIndex


def _digest(settings):
    return hashlib.sha256(
        json.dumps(settings, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


class TranscriptCache:

    def __init__(self, cache_root="./cache", enabled=True):
        self.cache_dir = Path(cache_root) / "audio"
        self.enabled = enabled

    # ---------- keys ----------

    def transcript_key(self, media_hash, transcriber_settings):
        return f"{media_hash[:16]}_{_digest(transcriber_settings)}"

    def index_dir(self, transcript_key, index_settings):
        return self.cache_dir / f"{transcript_key}__{_digest(index_settings)}"

    # ---------- transcript ----------

    def _transcript_path(self, transcript_key):
        return self.cache_dir / f"{transcript_key}.json"

    def load_transcript(self, transcript_key):
        """Return (segments, language) or None."""
        path = self._transcript_path(transcript_key)
        if not self.enabled or not path.exists():
            return None
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return segments_from_dicts(data["segments"]), data["language"]

    def save_transcript(self, transcript_key, segments, language):
        if not self.enabled:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with self._transcript_path(transcript_key).open("w", encoding="utf-8") as f:
            json.dump(
                {"language": language, "segments": segments_to_dicts(segments)},
                f,
                indent=2,
            )

    # ---------- index ----------

    def load_index(self, index_dir):
        index_dir = Path(index_dir)
        if not self.enabled or not (index_dir / "index.faiss").exists():
            return None
        return TranscriptIndex.load(index_dir)

    def save_index(self, index_dir, index):
        if self.enabled:
            index.save(index_dir)

    # ---------- cleanup ----------

    def clear(self, media_hash):
        """Delete every cached transcript and index for one media file."""
        if not self.cache_dir.exists():
            return
        for path in self.cache_dir.glob(f"{media_hash[:16]}_*"):
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
