from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "English to Tamil Language Translator"
    translation_model: str = Field(
        default="facebook/nllb-200-distilled-600M", alias="TRANSLATION_MODEL"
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
