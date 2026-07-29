from fastapi.testclient import TestClient

from app.main import create_app
import app.main as app_main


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
