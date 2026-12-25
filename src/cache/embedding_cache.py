import hashlib
import json
from pathlib import Path

import numpy as np

from src.preprocessing.video_loader import compute_video_hash
from src.preprocessing.vector_store import FaissVectorStore


class EmbeddingCache:
    def __init__(self, cache_root="./cache"):
        self.cache_root = Path(cache_root)
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def get_cache_path(
        self,
        video_path,
        sample_fps,
        max_frames,
        model_name,
        pretrained,
    ):
        video_hash = compute_video_hash(video_path)

        settings = {
            "video_hash": video_hash,
            "sample_fps": sample_fps,
            "max_frames": max_frames,
            "model_name": model_name,
            "pretrained": pretrained,
        }

        settings_string = json.dumps(settings, sort_keys=True)
        config_hash = hashlib.sha256(
            settings_string.encode()
        ).hexdigest()[:16]

        return self.cache_root / f"{video_hash}_{config_hash}"

    def load(self, cache_path):
        cache_path = Path(cache_path)
        manifest_path = cache_path / "manifest.json"

        if not manifest_path.exists():
            return None

        required_files = [
            cache_path / "index.faiss",
            cache_path / "metadata.json",
            cache_path / "embeddings.npy",
        ]

        if not all(path.exists() for path in required_files):
            return None

        print("Embedding cache hit. Loading saved FAISS index.")

        store = FaissVectorStore.load(cache_path)
        embeddings = np.load(cache_path / "embeddings.npy")

        return store, embeddings

    def save(self, cache_path, store, embeddings):
        cache_path = Path(cache_path)
        cache_path.mkdir(parents=True, exist_ok=True)

        store.save(cache_path)

        np.save(cache_path / "embeddings.npy", embeddings)

        manifest = {
            "embedding_count": int(len(embeddings)),
            "embedding_dimension": int(embeddings.shape[1]),
        }

        with (cache_path / "manifest.json").open("w") as f:
            json.dump(manifest, f, indent=2)

        print("Saved embeddings and FAISS index to cache.")
