"""
embeddings.py
─────────────
Wraps Sentence-Transformer models to produce dense vector embeddings
for use with FAISS or Chroma vector stores.

Supported models:
  - sentence-transformers/all-MiniLM-L6-v2  (fast, 384-dim)
  - sentence-transformers/all-mpnet-base-v2  (quality, 768-dim)
  - BAAI/bge-small-en-v1.5                   (best open-source small)
"""
import logging
import numpy as np
from typing import List, Union

import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import cfg

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Thin wrapper around SentenceTransformer for batch encoding."""

    def __init__(self, model_name: str = None):
        self.model_name = model_name or cfg.EMBEDDING_MODEL
        self.device     = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(f"Loading embedding model: {self.model_name}  (device={self.device})")
        self.model = SentenceTransformer(self.model_name, device=self.device)
        self.dim   = self.model.get_sentence_embedding_dimension()
        logger.info(f"  Embedding dim = {self.dim}")

    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 64,
        show_progress: bool = True,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Encode one or more texts into dense embeddings.

        Returns:
            np.ndarray of shape (N, dim), dtype float32
        """
        if isinstance(texts, str):
            texts = [texts]

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
        )
        return embeddings.astype("float32")

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query string, return shape (1, dim)."""
        return self.encode([query], show_progress=False)


# ─────────────────────────────────────────────────────────────────────────────
# Singleton helper – reuse one model instance across the app
# ─────────────────────────────────────────────────────────────────────────────
_model_instance: EmbeddingModel = None


def get_embedding_model(model_name: str = None) -> EmbeddingModel:
    global _model_instance
    name = model_name or cfg.EMBEDDING_MODEL
    if _model_instance is None or _model_instance.model_name != name:
        _model_instance = EmbeddingModel(name)
    return _model_instance


# ─────────────────────────────────────────────────────────────────────────────
# Comparison helper (used in evaluation notebook)
# ─────────────────────────────────────────────────────────────────────────────
AVAILABLE_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "BAAI/bge-small-en-v1.5",
]


def compare_embedders(query: str, docs: List[str]) -> dict:
    """
    Run the same query across multiple embedding models.
    Returns cosine similarity scores for each model.
    """
    results = {}
    for model_name in AVAILABLE_MODELS:
        m   = EmbeddingModel(model_name)
        q   = m.encode_query(query)
        d   = m.encode(docs, show_progress=False)
        # cosine sim (embeddings already normalized)
        sims = (d @ q.T).flatten().tolist()
        results[model_name] = {doc: round(sim, 4) for doc, sim in zip(docs, sims)}
    return results


if __name__ == "__main__":
    model = get_embedding_model()
    sample = ["What is retrieval-augmented generation?",
              "RAG combines retrieval with language generation."]
    vecs = model.encode(sample)
    print(f"Encoded {len(sample)} texts → shape {vecs.shape}")
    cos_sim = (vecs[0] @ vecs[1]).item()
    print(f"Cosine similarity: {cos_sim:.4f}")
