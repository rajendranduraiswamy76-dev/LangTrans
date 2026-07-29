from fastapi.testclient import TestClient
import pytest

from app.main import create_app
import app.main as app_main
from app.services.pipeline import build_pipeline
from app.services.translator import build_translator


class DummyPipeline:
    def translate_with_context(self, text: str, top_k: int, min_context_score: float):
        return "வணக்கம்", [
            {
                "english_term": "Machine Learning",
                "tamil_hint": "இயந்திரக் கற்றல்",
                "domain": "technology",
                "score": 0.9,
            }
        ]


def test_translate_success():
    app = create_app()
    app.dependency_overrides[app_main.get_translation_pipeline] = lambda: DummyPipeline()

    client = TestClient(app)
    response = client.post("/api/translate", json={"text": "Hello world"})

    assert response.status_code == 200
    data = response.json()
    assert data["translated_text"] == "வணக்கம்"
    assert data["contexts"][0]["english_term"] == "Machine Learning"


def test_translate_input_validation():
    app = create_app()
    app.dependency_overrides[app_main.get_translation_pipeline] = lambda: DummyPipeline()
    client = TestClient(app)

    response = client.post("/api/translate", json={"text": ""})
    assert response.status_code == 422


def test_remote_translator_requires_url():
    with pytest.raises(ValueError):
        build_translator(
            backend="remote",
            model_name="facebook/nllb-200-distilled-600M",
            remote_translation_url=None,
            timeout_seconds=60,
            source_lang="eng_Latn",
            target_lang="tam_Taml",
            enforce_tamil_output=True,
            fallback_model_name="facebook/nllb-200-distilled-600M",
        )


def test_remote_rag_requires_url():
    with pytest.raises(ValueError):
        build_pipeline(
            knowledge_base_path="data/knowledge_base.json",
            rag_backend="remote",
            translation_backend="local",
            translation_model="facebook/nllb-200-distilled-600M",
            translation_source_lang="eng_Latn",
            translation_target_lang="tam_Taml",
            enforce_tamil_output=False,
            fallback_translation_model="facebook/nllb-200-distilled-600M",
            remote_translation_url=None,
            remote_translation_timeout_seconds=10,
            remote_rag_url=None,
            remote_rag_timeout_seconds=10,
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        )
