from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Dict, Optional

from src.preprocessing.video_loader import compute_video_hash


@dataclass
class VLMCacheStats:
    hits: int = 0
    misses: int = 0

    @property
    def calls_avoided(self) -> int:
        return self.hits

    @property
    def total_lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.hits / self.total_lookups if self.total_lookups > 0 else 0.0

    def reset(self) -> None:
        self.hits = 0
        self.misses = 0


class VLMCache:
    """Caches VLM textual frame descriptions by (video_config_key, frame_id)."""

    def __init__(self, cache_root: str | Path = "./cache", enabled: bool = True):
        self.cache_dir = Path(cache_root) / "vlm"
        self.enabled = enabled
        self.stats = VLMCacheStats()
        # L1 in-memory cache: cache_key -> {str(frame_id): {timestamp_sec, description}}
        self._memory: Dict[str, Dict[str, dict]] = {}

    def get_cache_key(
        self,
        video_path: str | Path,
        sample_fps: float,
        max_frames: int,
        vlm_model_name: str,
        prompt_version: str = "v1",
    ) -> str:
        video_hash = compute_video_hash(video_path)
        settings = {
            "video_hash": video_hash,
            "sample_fps": sample_fps,
            "max_frames": max_frames,
            "vlm_model_name": vlm_model_name,
            "prompt_version": prompt_version,
        }
        digest = hashlib.sha256(
            json.dumps(settings, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        return f"{video_hash[:16]}_{digest}"

    def _load_video_entries(self, cache_key: str) -> Dict[str, dict]:
        if cache_key in self._memory:
            return self._memory[cache_key]

        json_path = self.cache_dir / f"{cache_key}.json"
        if json_path.exists():
            with json_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            self._memory[cache_key] = data
            return data

        self._memory[cache_key] = {}
        return self._memory[cache_key]

    def get(self, cache_key: str, frame_id: int) -> Optional[str]:
        if not self.enabled:
            self.stats.misses += 1
            return None

        entries = self._load_video_entries(cache_key)
        entry = entries.get(str(frame_id))
        if entry is not None:
            self.stats.hits += 1
            return entry["description"]

        self.stats.misses += 1
        return None

    def put(self, cache_key: str, frame_id: int, timestamp_sec: float, description: str) -> None:
        if not self.enabled:
            return
        entries = self._load_video_entries(cache_key)
        entries[str(frame_id)] = {
            "frame_id": frame_id,
            "timestamp_sec": timestamp_sec,
            "description": description,
        }

    def clear(self, cache_key: str) -> None:
        """Delete one video's cached descriptions from memory and disk."""
        self._memory.pop(cache_key, None)
        json_path = self.cache_dir / f"{cache_key}.json"
        if json_path.exists():
            json_path.unlink()

    def save(self, cache_key: str) -> None:
        if not self.enabled or cache_key not in self._memory:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        json_path = self.cache_dir / f"{cache_key}.json"
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(self._memory[cache_key], f, indent=2)