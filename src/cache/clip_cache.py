from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, List, Tuple

import numpy as np

from src.preprocessing.embedder import CLIPEmbedder
from src.preprocessing.vector_store import FaissVectorStore, FrameMetadata
from src.preprocessing.video_loader import FrameData, compute_video_hash, extract_frames


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


class CLIPCacheManager:
    """Caches video frame extraction + CLIP embeddings + FAISS index."""

    def __init__(self, cache_dir: str | Path = "./cache", enabled: bool = True):
        self.cache_root = Path(cache_dir) / "clip"
        self.enabled = enabled
        self.stats = CacheStats()
        # Fast L1 in-memory cache + L2 disk cache
        self._memory_cache: Dict[str, Tuple[FaissVectorStore, List[FrameData]]] = {}

    def _make_key(self, video_hash: str, sample_fps: float, model_name: str) -> str:
        safe_model = model_name.replace("/", "_")
        return f"{video_hash}_fps{sample_fps}_{safe_model}"

    def get_or_build_index(
        self,
        video_path: str | Path,
        embedder: CLIPEmbedder,
        sample_fps: float = 1.0,
        max_frames: int = 120,
        batch_size: int = 32,
    ) -> Tuple[FaissVectorStore, List[FrameData], dict]:
        t0 = time.perf_counter()
        video_hash = compute_video_hash(video_path)
        key = self._make_key(video_hash, sample_fps, embedder.model_name)
        entry_dir = self.cache_root / key

        # 1. Check L1 (Memory) Cache
        if self.enabled and key in self._memory_cache:
            self.stats.hits += 1
            store, frames = self._memory_cache[key]
            return store, frames, {
                "cache_hit": True,
                "tier": "memory",
                "elapsed_sec": round(time.perf_counter() - t0, 4),
            }

        # 2. Check L2 (Disk) Cache
        if self.enabled and (entry_dir / "index.faiss").exists():
            self.stats.hits += 1
            store = FaissVectorStore.load(entry_dir)
            # Re-extract lightweight PIL frames when needed by Vision Agent later
            frames = extract_frames(video_path, sample_fps=sample_fps, max_frames=max_frames)
            self._memory_cache[key] = (store, frames)
            return store, frames, {
                "cache_hit": True,
                "tier": "disk",
                "elapsed_sec": round(time.perf_counter() - t0, 4),
            }

        # 3. Cache Miss -> Full OpenCV + CLIP + FAISS Build
        self.stats.misses += 1
        frames = extract_frames(video_path, sample_fps=sample_fps, max_frames=max_frames)
        images = [f.image for f in frames]
        embeddings = embedder.encode_images(images, batch_size=batch_size)

        metadata = [FrameMetadata(frame_id=f.frame_id, timestamp_sec=f.timestamp_sec) for f in frames]
        dim = embeddings.shape[1] if len(embeddings) > 0 else 512
        store = FaissVectorStore(dim=dim)
        store.add(embeddings, metadata)

        if self.enabled:
            store.save(entry_dir)
            np.save(entry_dir / "embeddings.npy", embeddings)
            self._memory_cache[key] = (store, frames)

        return store, frames, {
            "cache_hit": False,
            "tier": "compute",
            "elapsed_sec": round(time.perf_counter() - t0, 4),
        }