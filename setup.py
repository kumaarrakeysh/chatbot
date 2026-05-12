"""
setup.py  –  One-shot setup: download dataset, build corpus, build vector index.
Run this ONCE before launching the Streamlit app or the CLI chatbot.

Usage:
    python setup.py                        # default: FAISS, 5000 NQ samples
    python setup.py --db chroma            # use ChromaDB
    python setup.py --sample 1000          # smaller sample (faster)
    python setup.py --sample -1            # full dataset (~323k, ~30 min)
"""
import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    level=logging.INFO,
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main(args):
    from config import cfg
    from data_pipeline import load_nq_open, build_corpus_from_nq_open, save_corpus, load_corpus
    from vector_store  import get_vector_store
    from embeddings    import get_embedding_model

    corpus_path = cfg.NQ_DATASET_PATH / "corpus.parquet"

    # ── Step 1: Download + build corpus ───────────────────────────────────────
    if corpus_path.exists() and not args.force:
        logger.info(f"Corpus already exists at {corpus_path}. Skipping download.")
        logger.info("  (Use --force to rebuild.)")
        texts, metas = load_corpus()
    else:
        logger.info("Step 1/3: Downloading NQ-Open dataset …")
        df = load_nq_open(split="train", sample_size=args.sample)

        logger.info("Step 1/3: Building text corpus …")
        texts, metas = build_corpus_from_nq_open(df)
        save_corpus(texts, metas)

    # ── Step 2: Embed + build index ───────────────────────────────────────────
    logger.info(f"\nStep 2/3: Building {args.db.upper()} vector index …")
    emb   = get_embedding_model(args.embedder)
    store = get_vector_store(args.db, emb)
    store.build(texts, metas)
    store.save()

    # ── Step 3: Smoke test ────────────────────────────────────────────────────
    logger.info("\nStep 3/3: Smoke-testing retrieval …")
    store.load()
    test_q = "Who invented the telephone?"
    results = store.search(test_q, top_k=3)
    logger.info(f"  Query: '{test_q}'")
    for i, r in enumerate(results, 1):
        logger.info(f"  [{i}] score={r['score']:.4f}  {r['text'][:80].replace(chr(10),' ')} …")

    logger.info("\n✅  Setup complete!")
    logger.info(f"    Corpus     : {len(texts):,} chunks  →  {corpus_path}")
    logger.info(f"    Vector DB  : {args.db.upper()}  →  {cfg.VECTORSTORE_PATH}")
    logger.info("\nNext steps:")
    logger.info("  • Launch web app : streamlit run app.py")
    logger.info("  • CLI chatbot    : python rag_pipeline.py")
    logger.info("  • Evaluate       : python evaluation.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Chatbot Setup")
    parser.add_argument("--db",       default="faiss",  choices=["faiss", "chroma"],
                        help="Vector database backend")
    parser.add_argument("--embedder", default=None,
                        help="Sentence-transformer model name")
    parser.add_argument("--sample",   type=int, default=5000,
                        help="Number of NQ-Open rows to use (-1 = all)")
    parser.add_argument("--force",    action="store_true",
                        help="Rebuild corpus even if it already exists")
    args = parser.parse_args()

    try:
        main(args)
    except KeyboardInterrupt:
        logger.info("\nInterrupted.")
        sys.exit(0)
