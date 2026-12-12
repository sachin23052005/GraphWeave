"""
OpenAI text-embedding-3-small — Chroma embedding function
==========================================================
Replaces Chroma's local DefaultEmbeddingFunction with real API embeddings:
OpenAI `text-embedding-3-small`, called through the API key + base URL from
the shared root `.env`.

- Native OpenAI key  -> model id `text-embedding-3-small`
- OpenRouter key     -> model id `openai/text-embedding-3-small`
                        (OpenRouter exposes POST /api/v1/embeddings)

Usage from any pipeline:

    from embedding_client import OpenAIEmbeddingFunction
    ef = OpenAIEmbeddingFunction()
    chroma.get_or_create_collection(name=..., embedding_function=ef)
"""

from __future__ import annotations

import os
from typing import List, Optional

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from openai import OpenAI

OPENROUTER_MODEL = "openai/text-embedding-3-small"
OPENAI_MODEL = "text-embedding-3-small"

# to decide which embedding model tto use 
def resolve_embedding_model() -> str:
    """EMBEDDING_MODEL from .env wins; otherwise pick by key prefix."""
    configured = os.getenv("EMBEDDING_MODEL")
    if configured:
        return configured
    key = os.getenv("OPENAI_API_KEY", "")
    return OPENROUTER_MODEL if key.startswith("sk-or-") else OPENAI_MODEL


# 
class OpenAIEmbeddingFunction(EmbeddingFunction[Documents]):
    """
    Chroma-compatible embedding function backed by
    OpenAI `text-embedding-3-small` (via OpenRouter or OpenAI).
    """

    def __init__(self, model: Optional[str] = None, batch_size: int = 100):
        self.model = model or resolve_embedding_model()

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing. Add it to .env at the project root."
            )

        base_url = os.getenv("OPENAI_BASE_URL")
        if not base_url and api_key.startswith("sk-or-"):
            base_url = "https://openrouter.ai/api/v1"

        client_opts: dict = {"api_key": api_key}
        if base_url:
            client_opts["base_url"] = base_url

        self._client = OpenAI(**client_opts)
        self.batch_size = batch_size

    @staticmethod
    def name() -> str:
        return "openai_text_embedding_3_small"

    def default_space(self) -> str:
        # cosine similarity ranks same-language code much better than L2
        return "cosine"

    def get_config(self) -> dict:
        return {"model": self.model}

    @staticmethod
    def build_from_config(config: Optional[dict] = None) -> "OpenAIEmbeddingFunction":
        model = (config or {}).get("model")
        return OpenAIEmbeddingFunction(model=model)

    def __call__(self, input: Documents) -> Embeddings:
        """Chroma calls this with a list of document strings."""
        if isinstance(input, str):
            input = [input]
        texts = [t for t in input if t is not None]

        vectors: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            response = self._client.embeddings.create(model=self.model, input=batch)
            # OpenAI returns one item per input, in the same order.
            vectors.extend([d.embedding for d in response.data])
        return vectors
