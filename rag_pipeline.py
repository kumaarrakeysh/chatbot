"""
rag_pipeline.py
───────────────
Main RAG pipeline: ties together retrieval + (optional) reranking + generation.

Usage:
    from rag_pipeline import RAGPipeline
    pipeline = RAGPipeline()
    result   = pipeline.query("What is retrieval-augmented generation?")
    print(result["answer"])
"""
import logging
import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Literal

from config import cfg
from embeddings import get_embedding_model
from vector_store import get_vector_store, CrossEncoderReranker
from generator import get_generator

logger = logging.getLogger(__name__)


@dataclass
class RAGResult:
    query:          str
    answer:         str
    sources:        List[Dict]          = field(default_factory=list)
    retrieval_ms:   float               = 0.0
    generation_ms:  float               = 0.0
    reranked:       bool                = False

    @property
    def total_ms(self) -> float:
        return self.retrieval_ms + self.generation_ms

    def to_dict(self) -> Dict:
        return {
            "query":         self.query,
            "answer":        self.answer,
            "sources":       self.sources,
            "retrieval_ms":  round(self.retrieval_ms, 1),
            "generation_ms": round(self.generation_ms, 1),
            "total_ms":      round(self.total_ms, 1),
            "reranked":      self.reranked,
        }


class RAGPipeline:
    """
    Full RAG pipeline.

    Parameters
    ----------
    db_type        : "faiss" | "chroma"
    use_reranker   : bool – apply cross-encoder reranking after retrieval
    llm_provider   : "openai" | "huggingface"
    top_k          : number of chunks to retrieve
    rerank_top_k   : number of chunks to keep after reranking
    load_existing  : load persisted vector store (False = build fresh from corpus)
    """

    def __init__(
        self,
        db_type:       str  = None,
        use_reranker:  bool = False,
        llm_provider:  str  = None,
        top_k:         int  = None,
        rerank_top_k:  int  = 3,
        load_existing: bool = True,
    ):
        self.top_k        = top_k       or cfg.TOP_K_RETRIEVAL
        self.rerank_top_k = rerank_top_k
        self.use_reranker = use_reranker

        # Components
        emb_model         = get_embedding_model()
        self.store        = get_vector_store(db_type, emb_model)
        self.generator    = get_generator(llm_provider)
        self.reranker     = CrossEncoderReranker() if use_reranker else None

        if load_existing:
            try:
                self.store.load()
                logger.info("Loaded existing vector store.")
            except FileNotFoundError:
                logger.warning(
                    "No existing vector store found. "
                    "Call pipeline.build(texts, metas) first."
                )

    # ── Build ─────────────────────────────────────────────────────────────────
    def build(
        self,
        texts:     List[str],
        metadatas: List[Dict] = None,
        save:      bool       = True,
    ):
        """Build vector index from a list of text chunks."""
        self.store.build(texts, metadatas)
        if save:
            self.store.save()

    # ── Query ─────────────────────────────────────────────────────────────────
    def query(
        self,
        user_query:  str,
        top_k:       int  = None,
        temperature: float = 0.2,
    ) -> RAGResult:
        """
        Full RAG query:
          1. Retrieve top-k relevant chunks
          2. (Optional) Rerank
          3. Generate answer with LLM
        """
        top_k = top_k or self.top_k

        # ── Retrieval ─────────────────────────────────────────────────────────
        t0 = time.perf_counter()
        results = self.store.search(user_query, top_k=top_k)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        logger.debug(
            f"Retrieved {len(results)} chunks in {retrieval_ms:.1f} ms"
        )

        # ── Reranking ─────────────────────────────────────────────────────────
        reranked = False
        if self.reranker and results:
            results  = self.reranker.rerank(user_query, results, top_k=self.rerank_top_k)
            reranked = True
            logger.debug(f"Reranked → {len(results)} chunks")

        # ── Generation ────────────────────────────────────────────────────────
        t1 = time.perf_counter()
        if results:
            answer = self.generator.generate(
                user_query, results, temperature=temperature
            )
        else:
            answer = "No relevant context found in the knowledge base."
        generation_ms = (time.perf_counter() - t1) * 1000

        return RAGResult(
            query=user_query,
            answer=answer,
            sources=results,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            reranked=reranked,
        )

    # ── Convenience: batch queries ────────────────────────────────────────────
    def batch_query(self, queries: List[str], **kwargs) -> List[RAGResult]:
        return [self.query(q, **kwargs) for q in queries]


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse, json

    parser = argparse.ArgumentParser(description="Interactive RAG pipeline")
    parser.add_argument("--db",      default="faiss",   choices=["faiss", "chroma"])
    parser.add_argument("--llm",     default="openai",  choices=["openai", "huggingface"])
    parser.add_argument("--rerank",  action="store_true")
    parser.add_argument("--topk",    type=int, default=5)
    args = parser.parse_args()

    pipeline = RAGPipeline(
        db_type=args.db,
        llm_provider=args.llm,
        use_reranker=args.rerank,
        top_k=args.topk,
    )

    print("\n🤖 RAG Chatbot  (type 'quit' to exit)\n")
    while True:
        q = input("You: ").strip()
        if q.lower() in ("quit", "exit", "q"):
            break
        if not q:
            continue
        result = pipeline.query(q)
        print(f"\nAnswer: {result.answer}")
        print(f"  ⏱  retrieval={result.retrieval_ms:.0f}ms  "
              f"generation={result.generation_ms:.0f}ms")
        print(f"  📄  Sources ({len(result.sources)}):")
        for i, s in enumerate(result.sources, 1):
            print(f"     [{i}] score={s['score']:.3f}  "
                  f"{s['text'][:80].replace(chr(10),' ')} …")
        print()
