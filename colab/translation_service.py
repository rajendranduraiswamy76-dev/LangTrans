import json
import re
from pathlib import Path

import faiss
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


MODEL_NAME = "facebook/nllb-200-distilled-600M"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)

app = FastAPI(title="Colab Translation + RAG Service")


STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "we",
    "what",
    "when",
    "where",
    "who",
    "why",
    "with",
    "you",
    "your",
}


DEFAULT_KNOWLEDGE_BASE = [
    {
        "english_term": "How are you",
        "tamil_hint": "நீங்கள் எப்படி இருக்கிறீர்கள்",
        "description": "A common greeting used to ask about someone's wellbeing.",
        "domain": "daily-conversation",
    },
    {
        "english_term": "Health Insurance",
        "tamil_hint": "சுகாதார காப்பீடு",
        "description": "Insurance coverage for medical expenses.",
        "domain": "finance",
    },
    {
        "english_term": "Machine Learning",
        "tamil_hint": "இயந்திரக் கற்றல்",
        "description": "A branch of artificial intelligence where systems learn from data.",
        "domain": "technology",
    },
]


def _tokenize(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-zA-Z]{3,}", text.lower()))
    return {token for token in tokens if token not in STOP_WORDS}


def _search_text(item: dict) -> str:
    return (
        f"Term: {item['english_term']}. Tamil: {item['tamil_hint']}. "
        f"Description: {item['description']}. Domain: {item['domain']}."
    )


def _load_knowledge_base() -> list[dict]:
    path = Path("knowledge_base.json")
    if path.exists():
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    return DEFAULT_KNOWLEDGE_BASE


KNOWLEDGE_BASE = _load_knowledge_base()
KB_SEARCH_TEXTS = [_search_text(item) for item in KNOWLEDGE_BASE]
KB_EMBEDDINGS = embedder.encode(KB_SEARCH_TEXTS).astype("float32")
faiss.normalize_L2(KB_EMBEDDINGS)
KB_INDEX = faiss.IndexFlatIP(KB_EMBEDDINGS.shape[1])
KB_INDEX.add(KB_EMBEDDINGS)


class TranslationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    src_lang: str = "eng_Latn"
    tgt_lang: str = "tam_Taml"


class TranslationResponse(BaseModel):
    translated_text: str


class RetrievalRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    top_k: int = 3
    min_score: float = 0.2


class RetrievedContext(BaseModel):
    english_term: str
    tamil_hint: str
    domain: str
    score: float


class RetrievalResponse(BaseModel):
    contexts: list[RetrievedContext]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/translate", response_model=TranslationResponse)
def translate(payload: TranslationRequest) -> TranslationResponse:
    requested_src = payload.src_lang
    requested_tgt = payload.tgt_lang

    lang_code_to_id = getattr(tokenizer, "lang_code_to_id", None)
    if isinstance(lang_code_to_id, dict):
        alias_map = {
            "eng_Latn": "en",
            "tam_Taml": "ta",
            "en": "eng_Latn",
            "ta": "tam_Taml",
        }
        if requested_src not in lang_code_to_id:
            candidate_src = alias_map.get(requested_src)
            if candidate_src and candidate_src in lang_code_to_id:
                requested_src = candidate_src

        if requested_tgt not in lang_code_to_id:
            candidate_tgt = alias_map.get(requested_tgt)
            if candidate_tgt and candidate_tgt in lang_code_to_id:
                requested_tgt = candidate_tgt

    if hasattr(tokenizer, "src_lang"):
        tokenizer.src_lang = requested_src

    model_inputs = tokenizer(
        payload.text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )

    forced_bos_token_id = None
    if isinstance(lang_code_to_id, dict):
        forced_bos_token_id = lang_code_to_id.get(requested_tgt)

    if forced_bos_token_id is None and hasattr(tokenizer, "convert_tokens_to_ids"):
        token_id = tokenizer.convert_tokens_to_ids(requested_tgt)
        if isinstance(token_id, int) and token_id >= 0:
            forced_bos_token_id = token_id

    generate_kwargs = {"max_length": 512}
    if forced_bos_token_id is not None:
        generate_kwargs["forced_bos_token_id"] = forced_bos_token_id

    generated = model.generate(**model_inputs, **generate_kwargs)
    translated_text = tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
    return TranslationResponse(translated_text=translated_text)


@app.post("/retrieve", response_model=RetrievalResponse)
def retrieve(payload: RetrievalRequest) -> RetrievalResponse:
    top_k = max(1, min(payload.top_k, len(KNOWLEDGE_BASE)))

    query_vector = embedder.encode([payload.text]).astype("float32")
    faiss.normalize_L2(query_vector)
    scores, ids = KB_INDEX.search(query_vector, top_k)

    query_tokens = _tokenize(payload.text)
    contexts: list[RetrievedContext] = []
    for idx, score in zip(ids[0], scores[0], strict=False):
        if idx == -1:
            continue
        semantic_score = float(score)
        if semantic_score < payload.min_score:
            continue

        item = KNOWLEDGE_BASE[idx]
        overlap_ratio = 0.0
        if query_tokens:
            chunk_tokens = _tokenize(_search_text(item))
            overlap = len(query_tokens.intersection(chunk_tokens))
            overlap_ratio = overlap / len(query_tokens)

        final_score = (0.75 * semantic_score) + (0.25 * overlap_ratio)
        contexts.append(
            RetrievedContext(
                english_term=item["english_term"],
                tamil_hint=item["tamil_hint"],
                domain=item["domain"],
                score=round(final_score, 4),
            )
        )

    contexts.sort(key=lambda item: item.score, reverse=True)
    return RetrievalResponse(contexts=contexts)
