from typing import Protocol


class Translator(Protocol):
    def translate(self, text: str) -> str: ...


class HuggingFaceTranslator:
    def __init__(self, model_name: str) -> None:
        from transformers import pipeline

        self._pipeline = pipeline("translation", model=model_name)

    def translate(self, text: str) -> str:
        output = self._pipeline(text)
        return output[0]["translation_text"]
