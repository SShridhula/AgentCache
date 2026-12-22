from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import List

import faiss
import numpy as np


@dataclass
class FrameMetadata:
    frame_id: int
    timestamp_sec: float


@dataclass
class RetrievalResult:
    frame_id: int
    timestamp_sec: float
    score: float


class FaissVectorStore:
    def __init__(self, dim: int = 512):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.metadata: List[FrameMetadata] = []

    def add(self, embeddings: np.ndarray, metadata: List[FrameMetadata]) -> None:
        if len(embeddings) != len(metadata):
            raise ValueError("Embeddings and metadata length mismatch.")
        if len(embeddings) == 0:
            return
        self.index.add(embeddings.astype(np.float32))
        self.metadata.extend(metadata)

    def search(self, query_emb: np.ndarray, top_k: int = 5) -> List[RetrievalResult]:
        if self.index.ntotal == 0:
            return []
        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_emb.astype(np.float32), k)

        results: List[RetrievalResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            meta = self.metadata[idx]
            results.append(
                RetrievalResult(
                    frame_id=meta.frame_id,
                    timestamp_sec=meta.timestamp_sec,
                    score=float(score),
                )
            )
        return results

    def save(self, directory: str | Path) -> None:
        dir_path = Path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(dir_path / "index.faiss"))
        with (dir_path / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump([asdict(m) for m in self.metadata], f, indent=2)

    @classmethod
    def load(cls, directory: str | Path) -> "FaissVectorStore":
        dir_path = Path(directory)
        index = faiss.read_index(str(dir_path / "index.faiss"))
        with (dir_path / "metadata.json").open("r", encoding="utf-8") as f:
            raw_meta = json.load(f)

        store = cls(dim=index.d)
        store.index = index
        store.metadata = [FrameMetadata(**m) for m in raw_meta]
        return store