from pathlib import Path

from app.config import get_settings
from app.services.pipeline import TranslationPipeline, build_pipeline


def get_translation_pipeline() -> TranslationPipeline:
    settings = get_settings()
    knowledge_base_path = Path(__file__).resolve().parent.parent / "data" / "knowledge_base.json"
    return build_pipeline(
        knowledge_base_path=str(knowledge_base_path),
        rag_backend=settings.rag_backend,
        translation_backend=settings.translation_backend,
        translation_model=settings.translation_model,
        translation_source_lang=settings.translation_source_lang,
        translation_target_lang=settings.translation_target_lang,
        enforce_tamil_output=settings.enforce_tamil_output,
        fallback_translation_model=settings.fallback_translation_model,
        remote_translation_url=settings.remote_translation_url,
        remote_translation_timeout_seconds=settings.remote_translation_timeout_seconds,
        remote_rag_url=settings.remote_rag_url,
        remote_rag_timeout_seconds=settings.remote_rag_timeout_seconds,
        embedding_model=settings.embedding_model,
    )
