from dataclasses import dataclass
import logging
from typing import Protocol

import httpx

from app.rag.knowledge_base import load_knowledge_base
from app.rag.vector_store import SearchResult, VectorStore
from app.schemas import RetrievedContext
from app.services.translator import Translator, build_translator


logger = logging.getLogger(__name__)


class Retriever(Protocol):
    def retrieve(self, text: str, top_k: int, min_context_score: float) -> list[RetrievedContext]: ...


@dataclass
class LocalRetriever:
    vector_store: VectorStore

    def retrieve(self, text: str, top_k: int, min_context_score: float) -> list[RetrievedContext]:
        retrieved = self.vector_store.search(
            text,
            top_k=top_k,
            min_score=min_context_score,
        )
        if not retrieved:
            retrieved = self.vector_store.keyword_fallback_search(text, top_k=top_k)

        return [self._to_context_row(item) for item in retrieved]

    @staticmethod
    def _to_context_row(result: SearchResult) -> RetrievedContext:
        return RetrievedContext(
            english_term=result.chunk.english_term,
            tamil_hint=result.chunk.tamil_hint,
            domain=result.chunk.domain,
            score=round(result.score, 4),
        )


@dataclass
class RemoteRetriever:
    base_url: str
    timeout_seconds: float

    def retrieve(self, text: str, top_k: int, min_context_score: float) -> list[RetrievedContext]:
        response = httpx.post(
            f"{self.base_url.rstrip('/')}/retrieve",
            json={"text": text, "top_k": top_k, "min_score": min_context_score},
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        rows = payload.get("contexts", [])
        output: list[RetrievedContext] = []
        for row in rows:
            output.append(
                RetrievedContext(
                    english_term=row["english_term"],
                    tamil_hint=row["tamil_hint"],
                    domain=row["domain"],
                    score=float(row["score"]),
                )
            )
        return output


@dataclass
class TranslationPipeline:
    retriever: Retriever
    translator: Translator

    def translate_with_context(
        self,
        text: str,
        top_k: int,
        min_context_score: float,
    ) -> tuple[str, list[RetrievedContext]]:
        try:
            context_rows = self.retriever.retrieve(text, top_k=top_k, min_context_score=min_context_score)
        except Exception as exc:
            logger.warning("Retrieval failed; proceeding without context: %s", exc)
            context_rows = []
        translated = self.translator.translate(text)
        return translated, context_rows

def build_pipeline(
    knowledge_base_path: str,
    rag_backend: str,
    translation_backend: str,
    translation_model: str,
    translation_source_lang: str,
    translation_target_lang: str,
    enforce_tamil_output: bool,
    fallback_translation_model: str,
    remote_translation_url: str | None,
    remote_translation_timeout_seconds: float,
    remote_rag_url: str | None,
    remote_rag_timeout_seconds: float,
    embedding_model: str,
) -> TranslationPipeline:
    normalized_rag_backend = rag_backend.lower().strip()
    if normalized_rag_backend == "remote":
        rag_url = remote_rag_url or remote_translation_url
        if not rag_url:
            raise ValueError("REMOTE_RAG_URL or REMOTE_TRANSLATION_URL must be set when RAG_BACKEND=remote")
        retriever: Retriever = RemoteRetriever(
            base_url=rag_url,
            timeout_seconds=remote_rag_timeout_seconds,
        )
    else:
        from sentence_transformers import SentenceTransformer

        chunks = load_knowledge_base(knowledge_base_path)
        embedder = SentenceTransformer(embedding_model)
        vector_store = VectorStore(embedder=embedder, chunks=chunks)
        retriever = LocalRetriever(vector_store=vector_store)

    translator = build_translator(
        backend=translation_backend,
        model_name=translation_model,
        remote_translation_url=remote_translation_url,
        timeout_seconds=remote_translation_timeout_seconds,
        source_lang=translation_source_lang,
        target_lang=translation_target_lang,
        enforce_tamil_output=enforce_tamil_output,
        fallback_model_name=fallback_translation_model,
    )
    return TranslationPipeline(retriever=retriever, translator=translator)
