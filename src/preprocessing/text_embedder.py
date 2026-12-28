"""Sentence embeddings for transcript search (text <-> text).

CLIP's text encoder is trained to match text to images and stops at 77
tokens, so transcript chunks use a model trained on sentence meaning instead.
BGE was trained with an instruction in front of queries but not passages,
which is how it tells a question from the text that answers it.
"""

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class TextEmbedder:

    def __init__(self, model_name="BAAI/bge-small-en-v1.5", device="auto"):
        if device == "auto":
            # mps is left out: this Mac's PyTorch build fails on Apple GPU kernels
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)
        self.query_instruction = (
            BGE_QUERY_INSTRUCTION if "bge" in model_name.lower() else ""
        )

    @property
    def dim(self):
        # sentence-transformers 6 renamed get_sentence_embedding_dimension
        getter = getattr(
            self.model,
            "get_embedding_dimension",
            self.model.get_sentence_embedding_dimension,
        )
        return getter()

    def encode_passages(self, texts, batch_size=32):
        """Return L2-normalized float32 embeddings of shape (N, D)."""
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return self.model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

    def encode_query(self, query):
        """Return an L2-normalized float32 embedding of shape (1, D)."""
        return self.model.encode(
            [self.query_instruction + query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
