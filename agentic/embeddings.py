"""Embedding providers for OpenAI compatible endpoints and deterministic tests."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Protocol


class EmbeddingProvider(Protocol):
    async def embed(self, text: str) -> list[float]: ...


class OpenAIEmbeddingProvider:
    def __init__(self, model: str, base_url: str | None = None) -> None:
        from langchain_openai import OpenAIEmbeddings

        self._embeddings = OpenAIEmbeddings(model=model, base_url=base_url or None)

    async def embed(self, text: str) -> list[float]:
        return await self._embeddings.aembed_query(text)


class HashEmbeddingProvider:
    """Small deterministic embedding used only by local tests and offline evaluation."""

    dimensions = 48

    async def embed(self, text: str) -> list[float]:
        counts: Counter[int] = Counter()
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            bucket = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16) % self.dimensions
            counts[bucket] += 1
        vector = [float(counts[index]) for index in range(self.dimensions)]
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    score = sum(a * b for a, b in zip(left, right))
    return max(0.0, min(1.0, score))
