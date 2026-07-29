from pathlib import Path

from app.config import get_settings
from app.services.pipeline import TranslationPipeline, build_pipeline


def get_translation_pipeline() -> TranslationPipeline:
    settings = get_settings()
    knowledge_base_path = Path(__file__).resolve().parent.parent / "data" / "knowledge_base.json"
    return build_pipeline(
        knowledge_base_path=str(knowledge_base_path),
        translation_model=settings.translation_model,
        embedding_model=settings.embedding_model,
    )
