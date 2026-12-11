"""Embedding models: Gemini (semantic, needs an API key) or a local offline fallback.

An embedding turns text into a list of numbers (a vector) such that texts with
similar meaning end up close together. Retrieval = "find the chunk vectors
closest to the question vector".
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

from langchain_core.embeddings import Embeddings

from . import config

STOPWORDS = set("""a an and are as at be by can do does for from has have how i if in is it its
of on or our than that the their there this to was we what when where which who why will with
you your my me may must should""".split())


class LocalHashEmbeddings(Embeddings):
    """Offline, dependency-free embeddings using the "hashing trick".

    Each word (and each pair of neighbouring words) is hashed into one of `dim`
    buckets; the vector counts how often each bucket is hit. It is LEXICAL - it
    matches words, not meaning ("laptop" will not match "computer") - so it is a
    teaching/demo stand-in for a real embedding model like Gemini's.
    """

    def __init__(self, dim: int = 2048):
        self.dim = dim

    @staticmethod
    def tokenize(text: str) -> list[str]:
        words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]
        words = [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]  # crude plural fix
        bigrams = [f"{a}_{b}" for a, b in zip(words, words[1:])]
        return words + bigrams

    def _bucket(self, token: str) -> tuple[int, float]:
        # md5, not Python's hash(): hash() changes every time Python starts, which would
        # make vectors stored yesterday incompatible with queries embedded today.
        h = int(hashlib.md5(token.encode()).hexdigest(), 16)
        return h % self.dim, (1.0 if (h >> 64) % 2 == 0 else -1.0)   # sign trick reduces collisions

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token, count in Counter(self.tokenize(text)).items():
            idx, sign = self._bucket(token)
            vec[idx] += sign * (1 + math.log(count))         # sub-linear term frequency
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]                        # unit length -> dot product = cosine

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def get_embeddings() -> Embeddings:
    if config.use_gemini():
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        # The LangChain wrapper embeds documents with task type RETRIEVAL_DOCUMENT and
        # questions with RETRIEVAL_QUERY, which Gemini optimizes for search.
        return GoogleGenerativeAIEmbeddings(model=config.GEMINI_EMBED_MODEL,
                                            google_api_key=config.GOOGLE_API_KEY)
    return LocalHashEmbeddings()
