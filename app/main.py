from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import get_settings
from app.dependencies import get_translation_pipeline
from app.schemas import TranslateRequest, TranslateResponse
from app.services.pipeline import TranslationPipeline


@lru_cache
def _templates() -> Jinja2Templates:
    template_dir = Path(__file__).resolve().parent / "templates"
    return Jinja2Templates(directory=str(template_dir))


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name)

    static_dir = Path(__file__).resolve().parent / "static"
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        return _templates().TemplateResponse(
            request=request,
            name="index.html",
            context={"app_name": settings.app_name},
        )

    @app.post("/api/translate", response_model=TranslateResponse)
    def translate(
        payload: TranslateRequest,
        pipeline: TranslationPipeline = Depends(get_translation_pipeline),
    ) -> TranslateResponse:
        translated, contexts = pipeline.translate_with_context(
            text=payload.text,
            top_k=settings.top_k,
            min_context_score=settings.min_context_score,
        )
        return TranslateResponse(
            input_text=payload.text,
            translated_text=translated,
            contexts=contexts,
        )

    return app


app = create_app()
