"""
config.py - Central configuration loader for the RAG Chatbot project.
Reads from .env file and exposes typed settings.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
load_dotenv(Path(__file__).parent / ".env")


class Config:
    # ── LLM ──────────────────────────────────────────────
    OPENAI_API_KEY: str        = os.getenv("OPENAI_API_KEY", "")
    HUGGINGFACE_API_KEY: str   = os.getenv("HUGGINGFACE_API_KEY", "")
    LLM_MODEL: str             = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
    LLM_PROVIDER: str          = os.getenv("LLM_PROVIDER", "openai")

    # ── Embedding ─────────────────────────────────────────
    EMBEDDING_MODEL: str       = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )

    # ── Vector DB ─────────────────────────────────────────
    VECTOR_DB: str             = os.getenv("VECTOR_DB", "faiss")
    VECTORSTORE_PATH: Path     = Path(os.getenv("VECTORSTORE_PATH", "vectorstore/"))

    # ── RAG ───────────────────────────────────────────────
    CHUNK_SIZE: int            = int(os.getenv("CHUNK_SIZE", 512))
    CHUNK_OVERLAP: int         = int(os.getenv("CHUNK_OVERLAP", 64))
    TOP_K_RETRIEVAL: int       = int(os.getenv("TOP_K_RETRIEVAL", 5))
    MAX_TOKENS: int            = int(os.getenv("MAX_TOKENS", 512))

    # ── Dataset ───────────────────────────────────────────
    NQ_DATASET_PATH: Path      = Path(os.getenv("NQ_DATASET_PATH", "data/nq_open"))
    NQ_SAMPLE_SIZE: int        = int(os.getenv("NQ_SAMPLE_SIZE", 5000))

    # ── Paths ─────────────────────────────────────────────
    LOGS_PATH: Path            = Path(os.getenv("LOGS_PATH", "logs/"))
    OUTPUTS_PATH: Path         = Path(os.getenv("OUTPUTS_PATH", "outputs/"))

    # ── Ensure dirs exist ─────────────────────────────────
    @classmethod
    def init_dirs(cls):
        for p in [cls.VECTORSTORE_PATH, cls.LOGS_PATH, cls.OUTPUTS_PATH,
                  cls.NQ_DATASET_PATH]:
            p.mkdir(parents=True, exist_ok=True)


cfg = Config()
cfg.init_dirs()
