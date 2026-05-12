"""
generator.py
────────────
LLM generation layer for the RAG pipeline.

Supported providers:
  - OpenAI (gpt-3.5-turbo, gpt-4, gpt-4o)
  - HuggingFace Inference API (Mistral, Llama, etc.)
"""

import logging
from typing import List, Dict

from config import cfg

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Prompt builder
# ─────────────────────────────────────────────────────────────────────────────

RAG_SYSTEM_PROMPT = """You are a helpful, precise question-answering assistant.
Answer the user's question ONLY using the provided context.
If the answer is not found in the context, say:
"I don't have enough information to answer that."

Always cite which context snippet(s) supported your answer
by referencing [Source 1], [Source 2], etc.

Be concise and factual. Do not hallucinate.
"""


def build_rag_prompt(query: str, context_chunks: List[Dict]) -> str:
    context_str = ""

    for i, chunk in enumerate(context_chunks, 1):
        text = chunk.get("text", "")
        score = chunk.get("score", 0)

        context_str += (
            f"\n[Source {i}] (relevance={score:.3f})\n"
            f"{text}\n"
        )

    return (
        f"Context:\n{context_str}\n"
        f"---\n"
        f"Question: {query}\n\n"
        f"Answer (cite sources):"
    )


# ─────────────────────────────────────────────────────────────────────────────
# OpenAI Generator
# ─────────────────────────────────────────────────────────────────────────────

class OpenAIGenerator:
    def __init__(self, model: str = None, api_key: str = None):
        from openai import OpenAI

        self.model = model or cfg.LLM_MODEL
        api_key = api_key or cfg.OPENAI_API_KEY

        self.client = OpenAI(api_key=api_key)

        logger.info(f"OpenAI generator ready: {self.model}")

    def generate(
        self,
        query: str,
        context_chunks: List[Dict],
        max_tokens: int = None,
        temperature: float = 0.2,
    ) -> str:

        user_msg = build_rag_prompt(query, context_chunks)

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": RAG_SYSTEM_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": user_msg,
                    },
                ],
                max_tokens=max_tokens or cfg.MAX_TOKENS,
                temperature=temperature,
            )

            return resp.choices[0].message.content.strip()

        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            return f"[Error generating response: {e}]"


# ─────────────────────────────────────────────────────────────────────────────
# HuggingFace Generator
# ─────────────────────────────────────────────────────────────────────────────

class HuggingFaceGenerator:
    def __init__(self, model: str = None, api_key: str = None):
        import requests as _requests

        self._requests = _requests

        self.model = model or cfg.LLM_MODEL
        self.api_key = api_key or cfg.HUGGINGFACE_API_KEY

        # Correct HF inference endpoint
        self.api_url = (
            f"https://api-inference.huggingface.co/models/{self.model}"
        )

        logger.info(f"HuggingFace generator ready: {self.model}")

    def generate(
        self,
        query: str,
        context_chunks: List[Dict],
        max_tokens: int = None,
        temperature: float = 0.2,
    ) -> str:

        user_msg = build_rag_prompt(query, context_chunks)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        # Prompt format for instruction-tuned models
        prompt = f"""
<s>[INST]
{RAG_SYSTEM_PROMPT}

{user_msg}
[/INST]
"""

        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": max_tokens or cfg.MAX_TOKENS,
                "temperature": temperature,
                "return_full_text": False,
            },
        }

        try:
            resp = self._requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=120,
            )

            resp.raise_for_status()

            result = resp.json()

            # HF response format
            if isinstance(result, list):
                return result[0]["generated_text"].strip()

            if "generated_text" in result:
                return result["generated_text"].strip()

            return str(result)

        except Exception as e:
            logger.error(f"HuggingFace API error: {e}")
            return f"[Error generating response: {e}]"


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def get_generator(provider: str = None):
    provider = provider or cfg.LLM_PROVIDER

    if provider == "openai":
        return OpenAIGenerator()

    elif provider == "huggingface":
        return HuggingFaceGenerator()

    else:
        raise ValueError(f"Unknown LLM provider: {provider}")


# ─────────────────────────────────────────────────────────────────────────────
# Test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    gen = get_generator()

    fake_chunks = [
        {
            "text": (
                "Retrieval-Augmented Generation (RAG) "
                "combines retrieval with generation."
            ),
            "score": 0.92,
        }
    ]

    answer = gen.generate(
        "What is RAG?",
        fake_chunks
    )

    print("Answer:\n")
    print(answer)