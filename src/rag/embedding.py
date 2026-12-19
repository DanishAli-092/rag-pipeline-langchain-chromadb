"""Embedding generation with Sentence-Transformers."""

from __future__ import annotations

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class EmbeddingManager:
    """Generates dense vector embeddings for text using a SentenceTransformer model."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        print(f"Model loaded. Embedding dimension: {self.dimension}")

    @property
    def dimension(self) -> int:
        """Size of the embedding vectors produced by the model."""
        getter = getattr(self.model, "get_embedding_dimension", None) or getattr(
            self.model, "get_sentence_embedding_dimension"
        )
        return int(getter())

    def generate_embeddings(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """Return an array of shape ``(len(texts), dimension)``."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        return self.model.encode(texts, show_progress_bar=show_progress)
