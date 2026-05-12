"""
app.py  –  RAG Chatbot Streamlit Web Application
─────────────────────────────────────────────────
Run with:
    streamlit run app.py
"""
import json
import time
import tempfile
from pathlib import Path
from typing import List, Dict

import streamlit as st
import pandas as pd

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Q&A Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }
    .main { background-color: #0f1117; }
    .stApp { background: linear-gradient(135deg, #0f1117 0%, #1a1f2e 100%); }

    .chat-bubble-user {
        background: linear-gradient(135deg, #2563eb, #1d4ed8);
        color: white;
        padding: 12px 18px;
        border-radius: 18px 18px 4px 18px;
        margin: 8px 0;
        max-width: 80%;
        float: right;
        clear: both;
        font-size: 0.95rem;
        box-shadow: 0 4px 15px rgba(37,99,235,0.3);
    }
    .chat-bubble-bot {
        background: linear-gradient(135deg, #1e293b, #0f172a);
        color: #e2e8f0;
        padding: 12px 18px;
        border-radius: 18px 18px 18px 4px;
        margin: 8px 0;
        max-width: 85%;
        float: left;
        clear: both;
        font-size: 0.95rem;
        border: 1px solid #334155;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    .source-card {
        background: #1e293b;
        border: 1px solid #3b82f6;
        border-left: 4px solid #3b82f6;
        border-radius: 8px;
        padding: 10px 14px;
        margin: 6px 0;
        font-size: 0.82rem;
        color: #94a3b8;
        font-family: 'IBM Plex Mono', monospace;
    }
    .metric-card {
        background: #1e293b;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        border: 1px solid #334155;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 600;
        color: #3b82f6;
        font-family: 'IBM Plex Mono', monospace;
    }
    .metric-label {
        font-size: 0.75rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .status-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
    }
    .badge-ready   { background: #064e3b; color: #10b981; }
    .badge-loading { background: #1e3a5f; color: #60a5fa; }
    .badge-error   { background: #450a0a; color: #f87171; }

    /* clearfix */
    .chat-container::after { content: ""; display: table; clear: both; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Session state init
# ─────────────────────────────────────────────────────────────────────────────
if "messages"       not in st.session_state: st.session_state.messages       = []
if "pipeline"       not in st.session_state: st.session_state.pipeline       = None
if "pipeline_ready" not in st.session_state: st.session_state.pipeline_ready = False
if "stats"          not in st.session_state: st.session_state.stats          = {"queries": 0, "total_ms": 0}


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar – Configuration
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Configuration")

    st.markdown("---")
    st.subheader("🔑 API Keys")
    openai_key = st.text_input("OpenAI API Key", type="password",
                               placeholder="sk-…",
                               help="Required if LLM Provider = OpenAI")
    hf_key     = st.text_input("HuggingFace Token", type="password",
                               placeholder="hf_…",
                               help="Required if LLM Provider = HuggingFace")

    st.markdown("---")
    st.subheader("🧠 Model Settings")

    llm_provider = st.selectbox("LLM Provider",  ["openai", "huggingface"])
    llm_model    = st.selectbox(
        "LLM Model",
        ["gpt-3.5-turbo", "gpt-4", "gpt-4o",
         "mistralai/Mistral-7B-Instruct-v0.2", "HuggingFaceH4/zephyr-7b-beta"]
    )
    embedder     = st.selectbox(
        "Embedding Model",
        ["sentence-transformers/all-MiniLM-L6-v2",
         "sentence-transformers/all-mpnet-base-v2",
         "BAAI/bge-small-en-v1.5"]
    )
    vector_db    = st.selectbox("Vector Database", ["faiss", "chroma"])
    top_k        = st.slider("Top-K Retrieval",    1, 10, 5)
    use_reranker = st.toggle("Use Cross-Encoder Reranker", value=False)

    st.markdown("---")
    st.subheader("📁 Data Source")
    data_source = st.radio("Source", ["NQ-Open (HuggingFace)", "Upload custom docs"])
    sample_size = st.number_input("NQ Sample Size", min_value=100, max_value=50000,
                                  value=3000, step=500,
                                  help="Number of NQ Q-A pairs to index")

    if data_source == "Upload custom docs":
        uploaded = st.file_uploader(
            "Upload PDF / TXT files",
            type=["pdf", "txt"],
            accept_multiple_files=True,
        )
    else:
        uploaded = None

    st.markdown("---")
    init_btn = st.button("🚀 Initialize Pipeline", use_container_width=True, type="primary")


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline initialisation
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def build_pipeline(
    openai_key, hf_key, llm_provider, llm_model,
    embedder, vector_db, top_k, use_reranker,
    data_source, sample_size, uploaded_files_bytes
):
    import os
    if openai_key: os.environ["OPENAI_API_KEY"]     = openai_key
    if hf_key:     os.environ["HUGGINGFACE_API_KEY"] = hf_key
    if llm_model:  os.environ["LLM_MODEL"]           = llm_model
    os.environ["LLM_PROVIDER"]    = llm_provider
    os.environ["EMBEDDING_MODEL"] = embedder
    os.environ["VECTOR_DB"]       = vector_db
    os.environ["TOP_K_RETRIEVAL"] = str(top_k)
    os.environ["NQ_SAMPLE_SIZE"]  = str(sample_size)

    # Re-import with fresh env
    import importlib, config as _cfg_mod
    importlib.reload(_cfg_mod)
    from config import cfg

    from embeddings    import EmbeddingModel
    from vector_store  import get_vector_store
    from generator     import get_generator
    from rag_pipeline  import RAGPipeline

    emb   = EmbeddingModel(embedder)
    store = get_vector_store(vector_db, emb)
    gen   = get_generator(llm_provider)

    pipeline = RAGPipeline(
        db_type=vector_db,
        use_reranker=use_reranker,
        llm_provider=llm_provider,
        top_k=top_k,
        load_existing=False,
    )

    # Build corpus
    if data_source == "NQ-Open (HuggingFace)":
        from data_pipeline import load_nq_open, build_corpus_from_nq_open
        df = load_nq_open(split="train", sample_size=sample_size)
        texts, metas = build_corpus_from_nq_open(df)
    else:
        from data_pipeline import clean_text, chunk_text
        texts, metas = [], []
        for name, content in (uploaded_files_bytes or []):
            raw   = content.decode("utf-8", errors="ignore")
            clean = clean_text(raw)
            for chunk in chunk_text(clean):
                texts.append(chunk)
                metas.append({"source": name})

    pipeline.build(texts, metas, save=False)
    return pipeline


if init_btn:
    with st.spinner("Initializing pipeline – this may take a minute …"):
        try:
            uploaded_bytes = None
            if uploaded:
                uploaded_bytes = [(f.name, f.read()) for f in uploaded]

            st.session_state.pipeline = build_pipeline(
                openai_key, hf_key, llm_provider, llm_model,
                embedder, vector_db, top_k, use_reranker,
                data_source, sample_size, uploaded_bytes,
            )
            st.session_state.pipeline_ready = True
            st.session_state.messages       = []   # fresh chat on reinit
            st.toast("✅ Pipeline ready!", icon="🚀")
        except Exception as e:
            st.error(f"Error initializing pipeline: {e}")
            st.session_state.pipeline_ready = False


# ─────────────────────────────────────────────────────────────────────────────
# Main Area
# ─────────────────────────────────────────────────────────────────────────────
st.title("🤖 RAG Q&A Chatbot")
st.caption("Retrieval-Augmented Generation · NQ-Open Dataset · GUVI × HCL Project")

# Status row
col_s1, col_s2, col_s3, col_s4 = st.columns(4)
with col_s1:
    badge = ("badge-ready", "● READY") if st.session_state.pipeline_ready else ("badge-loading", "○ NOT READY")
    st.markdown(f'<span class="status-badge {badge[0]}">{badge[1]}</span>', unsafe_allow_html=True)
with col_s2:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{st.session_state.stats["queries"]}</div><div class="metric-label">Queries</div></div>', unsafe_allow_html=True)
with col_s3:
    avg_ms = (st.session_state.stats["total_ms"] / max(st.session_state.stats["queries"], 1))
    st.markdown(f'<div class="metric-card"><div class="metric-value">{avg_ms:.0f}</div><div class="metric-label">Avg ms</div></div>', unsafe_allow_html=True)
with col_s4:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{vector_db.upper()}</div><div class="metric-label">Vector DB</div></div>', unsafe_allow_html=True)

st.markdown("---")

# Tabs
tab_chat, tab_sources, tab_eval, tab_about = st.tabs(
    ["💬 Chat", "📄 Retrieved Sources", "📊 Evaluation", "ℹ️ About"]
)

# ── Chat Tab ─────────────────────────────────────────────────────────────────
with tab_chat:
    # Chat history
    chat_html = '<div class="chat-container">'
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            chat_html += f'<div class="chat-bubble-user">🧑 {msg["content"]}</div>'
        else:
            chat_html += f'<div class="chat-bubble-bot">🤖 {msg["content"]}</div>'
    chat_html += "</div>"
    st.markdown(chat_html, unsafe_allow_html=True)

    # Input
    with st.form("chat_form", clear_on_submit=True):
        query = st.text_input(
            "Ask a question …",
            placeholder="e.g. Who wrote Harry Potter?",
            label_visibility="collapsed",
        )
        send = st.form_submit_button("Send ➤", type="primary", use_container_width=False)

    if send and query:
        if not st.session_state.pipeline_ready:
            st.warning("⚠️ Please initialize the pipeline first (sidebar → 🚀 Initialize Pipeline).")
        else:
            with st.spinner("Thinking …"):
                result = st.session_state.pipeline.query(query)
                st.session_state.stats["queries"]  += 1
                st.session_state.stats["total_ms"] += result.total_ms

            st.session_state.messages.append({"role": "user",      "content": query})
            st.session_state.messages.append({"role": "assistant",  "content": result.answer})

            # Store last result for sources tab
            st.session_state["last_result"] = result.to_dict()
            st.rerun()

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.session_state.pop("last_result", None)
        st.rerun()


# ── Sources Tab ───────────────────────────────────────────────────────────────
with tab_sources:
    last = st.session_state.get("last_result")
    if last:
        st.subheader(f"Query: {last['query']}")
        st.info(f"⏱ Retrieval: {last['retrieval_ms']:.0f} ms  |  "
                f"Generation: {last['generation_ms']:.0f} ms  |  "
                f"Reranked: {last['reranked']}")

        for i, src in enumerate(last["sources"], 1):
            score = src.get("rerank_score", src.get("score", 0))
            with st.expander(f"[Source {i}]  score={score:.4f}"):
                st.code(src["text"], language=None)
                meta = src.get("metadata", {})
                if meta:
                    st.json(meta)
    else:
        st.info("Ask a question in the Chat tab to see retrieved sources here.")


# ── Evaluation Tab ────────────────────────────────────────────────────────────
with tab_eval:
    st.subheader("📊 Automated Evaluation")
    st.markdown(
        "Run automated evaluation on a sample of NQ-Open validation questions. "
        "Metrics: ROUGE, BERTScore, Hit Rate @5, MRR @5, Latency."
    )
    eval_n = st.slider("Evaluation samples", 10, 300, 50, step=10)
    run_eval = st.button("▶️ Run Evaluation", disabled=(not st.session_state.pipeline_ready))

    if run_eval:
        with st.spinner(f"Evaluating on {eval_n} samples …"):
            try:
                from data_pipeline import load_nq_open
                from evaluation    import evaluate_pipeline
                eval_df  = load_nq_open(split="validation", sample_size=eval_n)
                metrics  = evaluate_pipeline(
                    st.session_state.pipeline, eval_df, n_samples=eval_n
                )
                st.success("Evaluation complete!")
                # Display as metric cards
                cols = st.columns(4)
                metric_map = {
                    "rouge1":          ("ROUGE-1",   "cols[0]"),
                    "rougeL":          ("ROUGE-L",   "cols[1]"),
                    "bertscore_f1":    ("BERTScore F1","cols[2]"),
                    "hit_rate_at_5":   ("Hit Rate @5","cols[3]"),
                }
                for key, (label, col_expr) in metric_map.items():
                    if key in metrics:
                        eval(col_expr).metric(label, f"{metrics[key]:.4f}")

                st.json(metrics)
            except Exception as e:
                st.error(f"Evaluation error: {e}")


# ── About Tab ─────────────────────────────────────────────────────────────────
with tab_about:
    st.markdown("""
## RAG Q&A Chatbot — GUVI × HCL Project

### Architecture
```
User Query
    │
    ▼
Embedding Model (Sentence Transformers)
    │
    ▼
Vector Store (FAISS / ChromaDB)  ──► Top-K Chunks
    │
    ▼ (optional)
Cross-Encoder Reranker
    │
    ▼
LLM Generator (GPT / Mistral)
    │
    ▼
Grounded Answer + Source Citations
```

### Dataset
- **Natural Questions (NQ-Open)**: ~3,500 real Google search queries with Wikipedia-grounded answers.

### Tech Stack
| Component | Options |
|-----------|---------|
| Embeddings | MiniLM-L6, MPNet, BGE |
| Vector DB | FAISS, ChromaDB |
| Reranker | cross-encoder/ms-marco |
| LLM | GPT-3.5/4, Mistral-7B |
| Framework | LangChain, HuggingFace |
| Web App | Streamlit |

### Key Skills
NLP · Embeddings · RAG · Vector Databases · LLMs · Python · HuggingFace
""")
