import numpy as np

from app.rag.knowledge_base import KnowledgeChunk
from app.rag.vector_store import VectorStore


class KeywordEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            lower = text.lower()
            vectors.append(
                [
                    1.0 if "machine learning" in lower else 0.0,
                    1.0 if "insurance" in lower else 0.0,
                    1.0 if "crop" in lower else 0.0,
                ]
            )
        return np.array(vectors, dtype=np.float32)


def test_vector_retrieval_relevance():
    chunks = [
        KnowledgeChunk("Machine Learning", "இயந்திரக் கற்றல்", "AI models", "technology"),
        KnowledgeChunk("Health Insurance", "சுகாதார காப்பீடு", "Medical coverage", "finance"),
        KnowledgeChunk("Crop Yield", "பயிர் விளைச்சல்", "Farm output", "agriculture"),
    ]

    store = VectorStore(embedder=KeywordEmbedder(), chunks=chunks)
    result = store.search("machine learning for students", top_k=1)

    assert len(result) == 1
    assert result[0].chunk.english_term == "Machine Learning"


def test_vector_retrieval_threshold_filters_irrelevant_results():
    chunks = [
        KnowledgeChunk("Machine Learning", "இயந்திரக் கற்றல்", "AI models", "technology"),
        KnowledgeChunk("Health Insurance", "சுகாதார காப்பீடு", "Medical coverage", "finance"),
    ]

    store = VectorStore(embedder=KeywordEmbedder(), chunks=chunks)
    result = store.search("completely unknown topic", top_k=2, min_score=0.1)

    assert result == []


def test_keyword_fallback_returns_relevant_context():
    chunks = [
        KnowledgeChunk("Machine Learning", "இயந்திரக் கற்றல்", "AI models", "technology"),
        KnowledgeChunk("Health Insurance", "சுகாதார காப்பீடு", "Medical coverage", "finance"),
    ]

    store = VectorStore(embedder=KeywordEmbedder(), chunks=chunks)
    result = store.keyword_fallback_search("I need health insurance support", top_k=2)

    assert len(result) >= 1
    assert result[0].chunk.english_term == "Health Insurance"
