"""
vector_store.py
───────────────
Builds and queries vector stores using FAISS or ChromaDB.
Supports:
  - Building index from scratch
  - Persisting / loading index from disk
  - Semantic search (top-k)
  - Reranking via cross-encoder
"""
import logging
import pickle
from pathlib import Path
from typing import List, Dict, Tuple, Literal, Optional

import numpy as np

from config import cfg
from embeddings import get_embedding_model, EmbeddingModel

logger = logging.getLogger(__name__)

VectorDBType = Literal["faiss", "chroma"]


# ─────────────────────────────────────────────────────────────────────────────
# FAISS Vector Store
# ─────────────────────────────────────────────────────────────────────────────
class FAISSVectorStore:
    """FAISS-based vector store with in-memory index + disk persistence."""

    def __init__(self, embedding_model: EmbeddingModel = None):
        import faiss
        self._faiss = faiss
        self.emb    = embedding_model or get_embedding_model()
        self.index  = None
        self.texts: List[str]      = []
        self.metadatas: List[Dict] = []

    def build(self, texts: List[str], metadatas: List[Dict] = None):
        """Encode texts and build a flat L2 index (cosine via normalized vecs)."""
        logger.info(f"Building FAISS index for {len(texts):,} chunks …")
        self.texts     = texts
        self.metadatas = metadatas or [{} for _ in texts]

        embeddings = self.emb.encode(texts, batch_size=128)  # shape (N, dim)
        dim        = embeddings.shape[1]

        # Inner-product index (cosine sim, since vecs are normalized)
        self.index = self._faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        logger.info(f"FAISS index ready: {self.index.ntotal:,} vectors, dim={dim}")

    def search(
        self, query: str, top_k: int = None
    ) -> List[Dict]:
        """
        Semantic search. Returns list of dicts:
          {text, metadata, score}
        """
        top_k = top_k or cfg.TOP_K_RETRIEVAL
        q_vec = self.emb.encode_query(query)  # (1, dim)

        scores, indices = self.index.search(q_vec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append({
                "text":     self.texts[idx],
                "metadata": self.metadatas[idx],
                "score":    float(score),
            })
        return results

    def save(self, path: Path = None):
        path = Path(path or cfg.VECTORSTORE_PATH / "faiss")
        path.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(self.index, str(path / "index.faiss"))
        with open(path / "corpus.pkl", "wb") as f:
            pickle.dump({"texts": self.texts, "metadatas": self.metadatas}, f)
        logger.info(f"FAISS index saved to {path}")

    def load(self, path: Path = None):
        path = Path(path or cfg.VECTORSTORE_PATH / "faiss")
        self.index = self._faiss.read_index(str(path / "index.faiss"))
        with open(path / "corpus.pkl", "rb") as f:
            data = pickle.load(f)
        self.texts     = data["texts"]
        self.metadatas = data["metadatas"]
        logger.info(f"FAISS index loaded: {self.index.ntotal:,} vectors")


# ─────────────────────────────────────────────────────────────────────────────
# Chroma Vector Store
# ─────────────────────────────────────────────────────────────────────────────
class ChromaVectorStore:
    """ChromaDB-based vector store with built-in persistence."""

    COLLECTION_NAME = "rag_chatbot"

    def __init__(self, embedding_model: EmbeddingModel = None):
        import chromadb
        from chromadb.config import Settings

        self.emb  = embedding_model or get_embedding_model()
        self.persist_dir = str(cfg.VECTORSTORE_PATH / "chroma")

        self.client = chromadb.PersistentClient(
            path=self.persist_dir,
        )
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"ChromaDB ready at {self.persist_dir}  "
            f"({self.collection.count()} existing docs)"
        )

    def build(self, texts: List[str], metadatas: List[Dict] = None):
        metadatas = metadatas or [{} for _ in texts]
        # Chroma requires string metadata values
        clean_metas = [
            {k: str(v) for k, v in m.items()} for m in metadatas
        ]
        logger.info(f"Encoding {len(texts):,} chunks for Chroma …")
        embeddings = self.emb.encode(texts, batch_size=128).tolist()

        # Batch upsert (Chroma max batch = 5461)
        BATCH = 5000
        for i in range(0, len(texts), BATCH):
            end = min(i + BATCH, len(texts))
            self.collection.upsert(
                ids=[str(j) for j in range(i, end)],
                documents=texts[i:end],
                embeddings=embeddings[i:end],
                metadatas=clean_metas[i:end],
            )
        logger.info(f"Chroma index ready: {self.collection.count():,} docs")

    def search(self, query: str, top_k: int = None) -> List[Dict]:
        top_k  = top_k or cfg.TOP_K_RETRIEVAL
        q_vec  = self.emb.encode_query(query)[0].tolist()

        result = self.collection.query(
            query_embeddings=[q_vec],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        docs      = result["documents"][0]
        metas     = result["metadatas"][0]
        distances = result["distances"][0]

        return [
            {
                "text":     doc,
                "metadata": meta,
                "score":    round(1 - dist, 4),   # convert distance → similarity
            }
            for doc, meta, dist in zip(docs, metas, distances)
        ]

    def save(self, *args, **kwargs):
        # Chroma persists automatically
        logger.info("Chroma auto-persisted.")

    def load(self, *args, **kwargs):
        # Already loaded in __init__
        logger.info(f"Chroma loaded: {self.collection.count():,} docs")


# ─────────────────────────────────────────────────────────────────────────────
# Reranker (Cross-Encoder)
# ─────────────────────────────────────────────────────────────────────────────
class CrossEncoderReranker:
    """
    Rerank top-k FAISS/Chroma results using a cross-encoder for higher precision.
    Uses: cross-encoder/ms-marco-MiniLM-L-6-v2 (small, fast).
    """

    MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self):
        from sentence_transformers import CrossEncoder
        logger.info(f"Loading cross-encoder: {self.MODEL_NAME}")
        self.ce = CrossEncoder(self.MODEL_NAME)

    def rerank(
        self, query: str, results: List[Dict], top_k: int = 3
    ) -> List[Dict]:
        """Re-score and re-sort results. Returns top_k after reranking."""
        pairs  = [(query, r["text"]) for r in results]
        scores = self.ce.predict(pairs)

        for r, s in zip(results, scores):
            r["rerank_score"] = float(s)

        results = sorted(results, key=lambda x: x["rerank_score"], reverse=True)
        return results[:top_k]


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────
def get_vector_store(
    db_type: VectorDBType = None,
    embedding_model: EmbeddingModel = None,
):
    db_type = db_type or cfg.VECTOR_DB
    emb     = embedding_model or get_embedding_model()

    if db_type == "faiss":
        return FAISSVectorStore(emb)
    elif db_type == "chroma":
        return ChromaVectorStore(emb)
    else:
        raise ValueError(f"Unknown vector DB type: {db_type}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI: Build index from saved corpus
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    from data_pipeline import load_corpus

    parser = argparse.ArgumentParser(description="Build vector index from corpus")
    parser.add_argument("--db", choices=["faiss", "chroma"], default="faiss")
    parser.add_argument("--embedder", type=str, default=None)
    args = parser.parse_args()

    texts, metas = load_corpus()
    store = get_vector_store(args.db)
    store.build(texts, metas)
    store.save()
    print(f"\n✅  {args.db.upper()} index built and saved.")
