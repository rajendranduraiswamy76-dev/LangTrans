from typing import Protocol


class Translator(Protocol):
    def translate(self, text: str) -> str: ...


class HuggingFaceTranslator:
    def __init__(self, model_name: str) -> None:
        from transformers import pipeline

        self._is_nllb = "nllb-200" in model_name.lower()
        pipeline_kwargs: dict[str, str] = {}
        if self._is_nllb:
            pipeline_kwargs["src_lang"] = "eng_Latn"
            pipeline_kwargs["tgt_lang"] = "tam_Taml"

        self._pipeline = pipeline("translation", model=model_name, **pipeline_kwargs)

    def translate(self, text: str) -> str:
        output = self._pipeline(text, max_length=512)
        return output[0]["translation_text"]
