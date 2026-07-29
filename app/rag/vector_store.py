from dataclasses import dataclass
import re
from typing import Protocol

import faiss
import numpy as np

from app.rag.knowledge_base import KnowledgeChunk


STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "we",
    "what",
    "when",
    "where",
    "who",
    "why",
    "with",
    "you",
    "your",
}


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


@dataclass
class SearchResult:
    chunk: KnowledgeChunk
    score: float


class VectorStore:
    def __init__(self, embedder: Embedder, chunks: list[KnowledgeChunk]) -> None:
        self._embedder = embedder
        self._chunks = chunks
        self._index = self._build_index(chunks)

    def _build_index(self, chunks: list[KnowledgeChunk]) -> faiss.Index:
        embeddings = self._embedder.encode([item.search_text for item in chunks]).astype(
            "float32"
        )
        faiss.normalize_L2(embeddings)
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        return index

    def search(self, query: str, top_k: int, min_score: float = 0.0) -> list[SearchResult]:
        query_vector = self._embedder.encode([query]).astype("float32")
        faiss.normalize_L2(query_vector)
        scores, ids = self._index.search(query_vector, top_k)
        query_tokens = self._tokenize(query)

        output: list[SearchResult] = []
        for idx, score in zip(ids[0], scores[0], strict=False):
            if idx == -1:
                continue
            normalized_score = float(score)
            if normalized_score < min_score:
                continue

            chunk = self._chunks[idx]
            chunk_tokens = self._tokenize(chunk.search_text)
            overlap_ratio = 0.0
            if query_tokens:
                overlap = len(query_tokens.intersection(chunk_tokens))
                overlap_ratio = overlap / len(query_tokens)
                if overlap == 0 and normalized_score < 0.55:
                    continue

            final_score = (0.75 * normalized_score) + (0.25 * overlap_ratio)
            output.append(SearchResult(chunk=chunk, score=final_score))

        output.sort(key=lambda item: item.score, reverse=True)
        return output

    def keyword_fallback_search(self, query: str, top_k: int) -> list[SearchResult]:
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scored: list[SearchResult] = []
        for chunk in self._chunks:
            chunk_tokens = self._tokenize(chunk.search_text)
            overlap = len(query_tokens.intersection(chunk_tokens))
            if overlap == 0:
                continue

            # Map overlap to a comparable 0..1 score range for display.
            score = overlap / max(len(query_tokens), 1)
            scored.append(SearchResult(chunk=chunk, score=score))

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        tokens = set(re.findall(r"[a-zA-Z]{3,}", text.lower()))
        return {token for token in tokens if token not in STOP_WORDS}
