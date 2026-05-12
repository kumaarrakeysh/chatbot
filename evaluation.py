"""
evaluation.py
─────────────
Evaluate RAG pipeline quality using:
  - ROUGE (lexical overlap)
  - BERTScore (semantic similarity)
  - Retrieval precision (hit rate @k)
  - Latency benchmarks
  - Model leaderboard across multiple configs
"""
import json
import logging
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import pandas as pd
import numpy as np

from config import cfg

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# ROUGE
# ─────────────────────────────────────────────────────────────────────────────
def compute_rouge(predictions: List[str], references: List[str]) -> Dict:
    """Compute ROUGE-1, ROUGE-2, ROUGE-L scores."""
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        r1, r2, rl = [], [], []
        for pred, ref in zip(predictions, references):
            scores = scorer.score(ref, pred)
            r1.append(scores["rouge1"].fmeasure)
            r2.append(scores["rouge2"].fmeasure)
            rl.append(scores["rougeL"].fmeasure)
        return {
            "rouge1": round(np.mean(r1), 4),
            "rouge2": round(np.mean(r2), 4),
            "rougeL": round(np.mean(rl), 4),
        }
    except ImportError:
        logger.warning("rouge_score not installed. Skipping ROUGE.")
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# BERTScore
# ─────────────────────────────────────────────────────────────────────────────
def compute_bertscore(predictions: List[str], references: List[str]) -> Dict:
    """Compute BERTScore F1."""
    try:
        from bert_score import score as bert_score
        P, R, F = bert_score(predictions, references, lang="en", verbose=False)
        return {
            "bertscore_precision": round(P.mean().item(), 4),
            "bertscore_recall":    round(R.mean().item(), 4),
            "bertscore_f1":        round(F.mean().item(), 4),
        }
    except ImportError:
        logger.warning("bert_score not installed. Skipping BERTScore.")
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# Retrieval Metrics
# ─────────────────────────────────────────────────────────────────────────────
def hit_rate_at_k(
    retrieved_chunks: List[List[str]],
    ground_truth_answers: List[str],
    k: int = 5,
) -> float:
    """
    Fraction of queries where the correct answer text appears
    in at least one of the top-k retrieved chunks.
    """
    hits = 0
    for chunks, gt in zip(retrieved_chunks, ground_truth_answers):
        gt_lower = gt.lower()
        for chunk in chunks[:k]:
            if gt_lower in chunk.lower():
                hits += 1
                break
    return round(hits / len(retrieved_chunks), 4) if retrieved_chunks else 0.0


def mrr_at_k(
    retrieved_chunks: List[List[str]],
    ground_truth_answers: List[str],
    k: int = 5,
) -> float:
    """Mean Reciprocal Rank @ k."""
    rr_sum = 0.0
    for chunks, gt in zip(retrieved_chunks, ground_truth_answers):
        gt_lower = gt.lower()
        for rank, chunk in enumerate(chunks[:k], 1):
            if gt_lower in chunk.lower():
                rr_sum += 1 / rank
                break
    return round(rr_sum / len(retrieved_chunks), 4) if retrieved_chunks else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Full Evaluation Run
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_pipeline(
    pipeline,
    eval_df: pd.DataFrame,
    question_col: str = "question",
    answer_col:   str = "answers",
    n_samples:    int = 200,
) -> Dict:
    """
    Run end-to-end evaluation.

    eval_df must have columns: question, answers (list or str).
    Returns dict of metrics.
    """
    eval_df = eval_df.head(n_samples)
    questions   = eval_df[question_col].tolist()
    gt_answers  = [
        a[0] if isinstance(a, list) else str(a)
        for a in eval_df[answer_col].tolist()
    ]

    predictions: List[str]       = []
    retrieved_texts: List[List[str]] = []
    latencies: List[float]       = []

    logger.info(f"Evaluating on {len(questions)} samples …")
    for q in questions:
        t0     = time.perf_counter()
        result = pipeline.query(q)
        latencies.append((time.perf_counter() - t0) * 1000)

        predictions.append(result.answer)
        retrieved_texts.append([s["text"] for s in result.sources])

    # Compute metrics
    metrics = {}
    metrics.update(compute_rouge(predictions, gt_answers))
    metrics.update(compute_bertscore(predictions, gt_answers))
    metrics["hit_rate_at_5"] = hit_rate_at_k(retrieved_texts, gt_answers, k=5)
    metrics["mrr_at_5"]      = mrr_at_k(retrieved_texts, gt_answers, k=5)
    metrics["avg_latency_ms"]= round(np.mean(latencies), 1)
    metrics["p95_latency_ms"]= round(np.percentile(latencies, 95), 1)
    metrics["n_samples"]     = len(questions)

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Leaderboard: compare multiple configs
# ─────────────────────────────────────────────────────────────────────────────
def run_leaderboard(
    eval_df: pd.DataFrame,
    configs: List[Dict],
    n_samples: int = 100,
    output_path: Path = None,
) -> pd.DataFrame:
    """
    configs = [
        {"db": "faiss",  "embedder": "all-MiniLM-L6-v2", "rerank": False, "llm": "openai"},
        {"db": "chroma", "embedder": "all-mpnet-base-v2", "rerank": True,  "llm": "openai"},
        ...
    ]
    """
    from rag_pipeline import RAGPipeline
    from embeddings import EmbeddingModel

    rows = []
    for cfg_dict in configs:
        label = (f"db={cfg_dict['db']}  "
                 f"emb={cfg_dict['embedder'].split('/')[-1]}  "
                 f"rerank={cfg_dict['rerank']}")
        logger.info(f"\n── Config: {label} ──")

        emb = EmbeddingModel(cfg_dict["embedder"])
        pipeline = RAGPipeline(
            db_type=cfg_dict["db"],
            use_reranker=cfg_dict.get("rerank", False),
            llm_provider=cfg_dict.get("llm", "openai"),
            load_existing=False,
        )

        # Build index for this config
        from data_pipeline import load_corpus
        texts, metas = load_corpus()
        pipeline.build(texts, metas, save=False)

        metrics = evaluate_pipeline(pipeline, eval_df, n_samples=n_samples)
        metrics["config"] = label
        rows.append(metrics)
        logger.info(f"  Metrics: {metrics}")

    board = pd.DataFrame(rows).set_index("config")
    board = board.sort_values("bertscore_f1", ascending=False)

    output_path = output_path or (cfg.OUTPUTS_PATH / "leaderboard.csv")
    board.to_csv(output_path)
    logger.info(f"\nLeaderboard saved to {output_path}")
    return board


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_pipeline import load_nq_open
    from rag_pipeline  import RAGPipeline

    print("Loading eval data …")
    df = load_nq_open(split="validation", sample_size=200)

    print("Loading pipeline …")
    pipeline = RAGPipeline(load_existing=True)

    metrics = evaluate_pipeline(pipeline, df, n_samples=100)
    print("\n📊 Evaluation Results:")
    for k, v in metrics.items():
        print(f"  {k:30s}: {v}")

    # Save
    (cfg.OUTPUTS_PATH / "eval_metrics.json").write_text(
        json.dumps(metrics, indent=2)
    )
    print(f"\n✅  Saved to {cfg.OUTPUTS_PATH}/eval_metrics.json")
