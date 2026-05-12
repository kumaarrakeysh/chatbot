"""
data_pipeline.py
────────────────
Downloads the NQ-Open dataset from HuggingFace, preprocesses passages,
and chunks them for embedding.

NQ-Open: ~3,569 train / 3,610 validation Q-A pairs.
Each item has {"question": str, "answer": [str, ...]}.
The 'context' (Wikipedia passages) is NOT included in NQ-Open; we treat
the answer strings as mini-documents and optionally fetch Wikipedia snippets.

For a richer corpus, we also support loading the full NQ dataset
(google/natural_questions) which includes long/short answer contexts.
"""
import re
import json
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import nltk
import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

from config import cfg

# ── Setup ─────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

for resource, path in [
    ("punkt_tab", "tokenizers/punkt_tab"),
    ("punkt",     "tokenizers/punkt"),
    ("stopwords", "corpora/stopwords"),
]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(resource, quiet=True)


# ─────────────────────────────────────────────────────────────────────────────
# Text Cleaning
# ─────────────────────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """Basic text cleaning: remove HTML tags, extra whitespace, special chars."""
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Remove special characters except sentence punctuation
    text = re.sub(r"[^\w\s.,!?;:()\-\']", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ─────────────────────────────────────────────────────────────────────────────
# Chunking
# ─────────────────────────────────────────────────────────────────────────────
def chunk_text(
    text: str,
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> List[str]:
    """
    Split text into overlapping character-level chunks.
    Tries to break at sentence boundaries.
    """
    chunk_size    = chunk_size    or cfg.CHUNK_SIZE
    chunk_overlap = chunk_overlap or cfg.CHUNK_OVERLAP

    sentences = nltk.sent_tokenize(text)
    chunks: List[str] = []
    current = ""

    for sent in sentences:
        if len(current) + len(sent) <= chunk_size:
            current += (" " if current else "") + sent
        else:
            if current:
                chunks.append(current.strip())
            # Start new chunk with overlap
            words = current.split()
            overlap_text = " ".join(words[-chunk_overlap // 5:]) if words else ""
            current = (overlap_text + " " + sent).strip()

    if current:
        chunks.append(current.strip())

    return [c for c in chunks if len(c) > 30]  # filter very short chunks


# ─────────────────────────────────────────────────────────────────────────────
# Dataset Loaders
# ─────────────────────────────────────────────────────────────────────────────
def load_nq_open(split: str = "train", sample_size: int = None) -> pd.DataFrame:
    """
    Load the NQ-Open dataset from HuggingFace.
    Returns a DataFrame with columns: [question, answers].
    """
    logger.info(f"Loading NQ-Open [{split}] from HuggingFace …")
    ds = load_dataset("nq_open", split=split, trust_remote_code=True)

    sample_size = sample_size or cfg.NQ_SAMPLE_SIZE
    if sample_size > 0:
        ds = ds.select(range(min(sample_size, len(ds))))

    df = pd.DataFrame({
        "question": ds["question"],
        "answers":  ds["answer"],          # list of acceptable answer strings
    })
    logger.info(f"  Loaded {len(df):,} rows.")
    return df


def load_nq_json(file_path: str) -> List[Dict]:
    """
    Load NQ dataset from a locally downloaded .jsonl file
    (the format from google-research-datasets/natural-questions).
    """
    logger.info(f"Loading NQ from {file_path} …")
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Reading JSONL"):
            record = json.loads(line)
            # Extract plain text from HTML document
            html = record.get("document_text", "")
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html, "html.parser")
            plain = soup.get_text(separator=" ", strip=True)
            data.append({
                "question":   record.get("question_text", ""),
                "document":   plain,
                "answers":    _extract_short_answers(record),
            })
    logger.info(f"  Loaded {len(data):,} records.")
    return data


def _extract_short_answers(record: Dict) -> List[str]:
    """Pull short answer strings from an NQ record."""
    answers = []
    for ann in record.get("annotations", []):
        for sa in ann.get("short_answers", []):
            start = sa.get("start_token", 0)
            end   = sa.get("end_token", 0)
            tokens = record.get("document_tokens", [])
            text  = " ".join(t["token"] for t in tokens[start:end])
            if text:
                answers.append(text)
    return answers


# ─────────────────────────────────────────────────────────────────────────────
# Build Document Corpus
# ─────────────────────────────────────────────────────────────────────────────
def build_corpus_from_nq_open(df: pd.DataFrame) -> Tuple[List[str], List[Dict]]:
    """
    Build a searchable corpus from NQ-Open.
    Each document = "Q: <question> A: <answer>" so the vector store has
    factual content to retrieve.

    Returns:
        texts     : list of chunk strings
        metadatas : parallel list of dicts with source info
    """
    texts: List[str]     = []
    metadatas: List[Dict] = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Building corpus"):
        question = clean_text(row["question"])
        answers  = row["answers"]

        for ans in answers:
            ans_clean = clean_text(str(ans))
            doc = f"Question: {question}\nAnswer: {ans_clean}"
            for chunk in chunk_text(doc):
                texts.append(chunk)
                metadatas.append({
                    "source":   "nq_open",
                    "row_id":   idx,
                    "question": question,
                    "answer":   ans_clean,
                })

    logger.info(f"Corpus built: {len(texts):,} chunks from {len(df):,} Q-A pairs.")
    return texts, metadatas


def build_corpus_from_nq_json(records: List[Dict]) -> Tuple[List[str], List[Dict]]:
    """Build corpus from full NQ JSONL records (with Wikipedia passages)."""
    texts: List[str]      = []
    metadatas: List[Dict] = []

    for idx, rec in tqdm(enumerate(records), total=len(records), desc="Building corpus"):
        doc_text = clean_text(rec.get("document", ""))
        question = clean_text(rec.get("question", ""))

        for chunk in chunk_text(doc_text):
            texts.append(chunk)
            metadatas.append({
                "source":   "nq_full",
                "row_id":   idx,
                "question": question,
                "answers":  str(rec.get("answers", [])),
            })

    logger.info(f"Corpus built: {len(texts):,} chunks.")
    return texts, metadatas


# ─────────────────────────────────────────────────────────────────────────────
# Save / Load processed data
# ─────────────────────────────────────────────────────────────────────────────
def save_corpus(texts: List[str], metadatas: List[Dict], out_dir: Path = None):
    out_dir = out_dir or cfg.NQ_DATASET_PATH
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_df = pd.DataFrame({"text": texts, "metadata": metadatas})
    corpus_df.to_parquet(out_dir / "corpus.parquet", index=False)
    logger.info(f"Corpus saved to {out_dir}/corpus.parquet  ({len(texts):,} chunks)")


def load_corpus(out_dir: Path = None) -> Tuple[List[str], List[Dict]]:
    out_dir = out_dir or cfg.NQ_DATASET_PATH
    path = out_dir / "corpus.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Corpus not found at {path}. Run build_corpus first.")
    df = pd.read_parquet(path)
    texts     = df["text"].tolist()
    metadatas = df["metadata"].tolist()
    logger.info(f"Corpus loaded: {len(texts):,} chunks")
    return texts, metadatas


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build RAG corpus from NQ dataset")
    parser.add_argument("--source", choices=["nq_open", "nq_json"], default="nq_open")
    parser.add_argument("--json_path", type=str, default=None,
                        help="Path to local NQ JSONL file (for nq_json source)")
    parser.add_argument("--sample", type=int, default=5000,
                        help="Number of rows to sample (-1 = all)")
    args = parser.parse_args()

    if args.source == "nq_open":
        df = load_nq_open(split="train", sample_size=args.sample)
        texts, metas = build_corpus_from_nq_open(df)
    else:
        if not args.json_path:
            raise ValueError("--json_path required for nq_json source")
        records = load_nq_json(args.json_path)
        texts, metas = build_corpus_from_nq_json(records)

    save_corpus(texts, metas)
    print(f"\n✅  Corpus ready: {len(texts):,} chunks saved.")
