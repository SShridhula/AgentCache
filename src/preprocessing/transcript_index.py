"""Group transcript segments into chunks and search them with FAISS.

A single Whisper segment can be as short as "Okay." and carry too little
meaning to match a question, so neighbouring segments are joined into chunks
of up to max_chunk_sec. Consecutive chunks share overlap_segments segments, so
a sentence near a chunk boundary is still found with its context.

This is a separate index from the CLIP frame index: the text embedder's
vectors live in a different space and cannot be compared with CLIP's.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import faiss
import numpy as np


@dataclass
class AudioChunk:
    chunk_id: int
    start_sec: float
    end_sec: float
    text: str


def chunk_segments(segments, max_chunk_sec=10.0, overlap_segments=1):
    """Join consecutive TranscriptSegments into AudioChunks."""
    chunks = []
    i = 0

    while i < len(segments):
        # Grow the chunk while it still fits; always take at least one segment
        j = i + 1
        while (
            j < len(segments)
            and segments[j].end_sec - segments[i].start_sec <= max_chunk_sec
        ):
            j += 1

        group = segments[i:j]
        chunks.append(
            AudioChunk(
                chunk_id=len(chunks),
                start_sec=group[0].start_sec,
                end_sec=group[-1].end_sec,
                text=" ".join(segment.text for segment in group),
            )
        )

        if j >= len(segments):
            break

        # Step back for overlap, but always move forward by at least one
        i = max(j - overlap_segments, i + 1)

    return chunks


class TranscriptIndex:
    """FAISS inner-product index over normalized chunk embeddings."""

    def __init__(self, dim):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: list[AudioChunk] = []

    def add(self, embeddings, chunks):
        if len(embeddings) != len(chunks):
            raise ValueError("Embeddings and chunks length mismatch.")
        if len(chunks) == 0:
            return
        self.index.add(np.asarray(embeddings, dtype=np.float32))
        self.chunks.extend(chunks)

    def search(self, query_embedding, top_k=3):
        """Return [(AudioChunk, score)], best first."""
        if self.index.ntotal == 0:
            return []

        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(
            np.asarray(query_embedding, dtype=np.float32), k
        )
        return [
            (self.chunks[idx], float(score))
            for score, idx in zip(scores[0], indices[0])
            if idx != -1
        ]

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        with (directory / "chunks.json").open("w", encoding="utf-8") as f:
            json.dump([asdict(c) for c in self.chunks], f, indent=2)

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        index = faiss.read_index(str(directory / "index.faiss"))
        with (directory / "chunks.json").open("r", encoding="utf-8") as f:
            chunks = [AudioChunk(**row) for row in json.load(f)]

        store = cls(dim=index.d)
        store.index = index
        store.chunks = chunks
        return store
