from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "English to Tamil Language Translator"
    rag_backend: str = Field(default="local", alias="RAG_BACKEND")
    translation_backend: str = Field(default="local", alias="TRANSLATION_BACKEND")
    translation_model: str = Field(
        default="facebook/nllb-200-distilled-600M", alias="TRANSLATION_MODEL"
    )
    translation_source_lang: str = Field(default="eng_Latn", alias="TRANSLATION_SOURCE_LANG")
    translation_target_lang: str = Field(default="tam_Taml", alias="TRANSLATION_TARGET_LANG")
    enforce_tamil_output: bool = Field(default=True, alias="ENFORCE_TAMIL_OUTPUT")
    fallback_translation_model: str = Field(
        default="facebook/nllb-200-distilled-600M",
        alias="FALLBACK_TRANSLATION_MODEL",
    )
    remote_translation_url: str | None = Field(
        default=None,
        alias="REMOTE_TRANSLATION_URL",
    )
    remote_translation_timeout_seconds: float = Field(
        default=60.0,
        alias="REMOTE_TRANSLATION_TIMEOUT_SECONDS",
    )
    remote_rag_url: str | None = Field(default=None, alias="REMOTE_RAG_URL")
    remote_rag_timeout_seconds: float = Field(
        default=60.0,
        alias="REMOTE_RAG_TIMEOUT_SECONDS",
    )
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", alias="EMBEDDING_MODEL"
    )
    top_k: int = Field(default=3, alias="TOP_K")
    min_context_score: float = Field(default=0.3, alias="MIN_CONTEXT_SCORE")
    max_input_chars: int = Field(default=500, alias="MAX_INPUT_CHARS")

    model_config = {
        "env_file": ".env",
        "extra": "ignore",
        "populate_by_name": True,
    }


@lru_cache
def get_settings() -> Settings:
    return Settings()
