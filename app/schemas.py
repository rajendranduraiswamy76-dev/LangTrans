from pydantic import BaseModel, Field


class TranslateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)


class RetrievedContext(BaseModel):
    english_term: str
    tamil_hint: str
    domain: str
    score: float


class TranslateResponse(BaseModel):
    input_text: str
    translated_text: str
    contexts: list[RetrievedContext]
