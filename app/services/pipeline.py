from dataclasses import dataclass

from app.rag.knowledge_base import load_knowledge_base
from app.rag.vector_store import SearchResult, VectorStore
from app.schemas import RetrievedContext
from app.services.translator import HuggingFaceTranslator


@dataclass
class TranslationPipeline:
    vector_store: VectorStore
    translator: HuggingFaceTranslator

    def translate_with_context(self, text: str, top_k: int) -> tuple[str, list[RetrievedContext]]:
        retrieved = self.vector_store.search(text, top_k=top_k)
        context_rows = [self._to_context_row(item) for item in retrieved]
        context_prefix = self._build_context_prefix(retrieved)
        translated = self.translator.translate(f"{context_prefix}\nSentence: {text}")
        return translated, context_rows

    @staticmethod
    def _to_context_row(result: SearchResult) -> RetrievedContext:
        return RetrievedContext(
            english_term=result.chunk.english_term,
            tamil_hint=result.chunk.tamil_hint,
            domain=result.chunk.domain,
            score=round(result.score, 4),
        )

    @staticmethod
    def _build_context_prefix(retrieved: list[SearchResult]) -> str:
        if not retrieved:
            return "Context: None"

        rows = [
            f"{item.chunk.english_term} -> {item.chunk.tamil_hint} ({item.chunk.domain})"
            for item in retrieved
        ]
        return "Context: " + "; ".join(rows)


def build_pipeline(
    knowledge_base_path: str,
    translation_model: str,
    embedding_model: str,
) -> TranslationPipeline:
    from sentence_transformers import SentenceTransformer

    chunks = load_knowledge_base(knowledge_base_path)
    embedder = SentenceTransformer(embedding_model)
    vector_store = VectorStore(embedder=embedder, chunks=chunks)
    translator = HuggingFaceTranslator(model_name=translation_model)
    return TranslationPipeline(vector_store=vector_store, translator=translator)
