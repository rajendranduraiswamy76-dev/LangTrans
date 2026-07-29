import re
from typing import Callable, Protocol

import httpx


class Translator(Protocol):
    def translate(self, text: str) -> str: ...


def _contains_tamil_script(text: str) -> bool:
    return bool(re.search(r"[\u0B80-\u0BFF]", text))


def _is_tamil_target(target_lang: str | None) -> bool:
    if not target_lang:
        return False
    normalized = target_lang.strip().lower()
    return normalized in {"tam_taml", "ta"}


class HuggingFaceTranslator:
    def __init__(self, model_name: str, source_lang: str | None = None, target_lang: str | None = None) -> None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        detected_src, detected_tgt = self._resolve_language_codes(model_name)
        self._src_lang = self._normalize_language_code(source_lang or detected_src)
        self._tgt_lang = self._normalize_language_code(target_lang or detected_tgt)

    def translate(self, text: str) -> str:
        import torch

        if self._src_lang and hasattr(self._tokenizer, "src_lang"):
            self._tokenizer.src_lang = self._src_lang

        model_inputs = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )

        generate_kwargs: dict[str, int] = {"max_length": 512}
        forced_bos = self._forced_bos_token_id()
        if forced_bos is not None:
            generate_kwargs["forced_bos_token_id"] = forced_bos

        with torch.no_grad():
            generated = self._model.generate(**model_inputs, **generate_kwargs)
        return self._tokenizer.batch_decode(generated, skip_special_tokens=True)[0]

    def _resolve_language_codes(self, model_name: str) -> tuple[str | None, str | None]:
        lowered_name = model_name.lower()
        if "nllb-200" in lowered_name:
            return "eng_Latn", "tam_Taml"

        lang_code_to_id = getattr(self._tokenizer, "lang_code_to_id", None)
        if not isinstance(lang_code_to_id, dict):
            return None, None

        if "eng_Latn" in lang_code_to_id and "tam_Taml" in lang_code_to_id:
            return "eng_Latn", "tam_Taml"

        if "en" in lang_code_to_id and "ta" in lang_code_to_id:
            return "en", "ta"

        return None, None

    def _forced_bos_token_id(self) -> int | None:
        if not self._tgt_lang:
            return None

        lang_code_to_id = getattr(self._tokenizer, "lang_code_to_id", None)
        if isinstance(lang_code_to_id, dict):
            return lang_code_to_id.get(self._tgt_lang)

        if hasattr(self._tokenizer, "convert_tokens_to_ids"):
            token_id = self._tokenizer.convert_tokens_to_ids(self._tgt_lang)
            if isinstance(token_id, int) and token_id >= 0:
                return token_id

        return None

    def _normalize_language_code(self, code: str | None) -> str | None:
        if code is None:
            return None

        lang_code_to_id = getattr(self._tokenizer, "lang_code_to_id", None)
        if not isinstance(lang_code_to_id, dict):
            return code

        if code in lang_code_to_id:
            return code

        alias_map = {
            "eng_Latn": "en",
            "tam_Taml": "ta",
            "en": "eng_Latn",
            "ta": "tam_Taml",
        }
        alias = alias_map.get(code)
        if alias and alias in lang_code_to_id:
            return alias

        return code


class RemoteTranslator:
    def __init__(
        self,
        base_url: str,
        timeout_seconds: float,
        source_lang: str | None,
        target_lang: str | None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._source_lang = source_lang
        self._target_lang = target_lang

    def translate(self, text: str) -> str:
        payload: dict[str, str] = {"text": text}
        if self._source_lang:
            payload["src_lang"] = self._source_lang
        if self._target_lang:
            payload["tgt_lang"] = self._target_lang

        response = httpx.post(
            f"{self._base_url}/translate",
            json=payload,
            timeout=self._timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        translated_text = payload.get("translated_text")
        if not isinstance(translated_text, str) or not translated_text.strip():
            raise ValueError("Remote translation service returned invalid translated_text")
        return translated_text


class TamilEnforcingTranslator:
    def __init__(
        self,
        primary: Translator,
        fallback_factory: Callable[[], Translator],
    ) -> None:
        self._primary = primary
        self._fallback_factory = fallback_factory
        self._fallback: Translator | None = None

    def translate(self, text: str) -> str:
        primary_text = self._primary.translate(text)
        if _contains_tamil_script(primary_text):
            return primary_text

        fallback_text = self._get_fallback().translate(text)
        if _contains_tamil_script(fallback_text):
            return fallback_text

        raise ValueError(
            "Translation did not produce Tamil output in either remote or fallback mode"
        )

    def _get_fallback(self) -> Translator:
        if self._fallback is None:
            self._fallback = self._fallback_factory()
        return self._fallback


def build_translator(
    backend: str,
    model_name: str,
    remote_translation_url: str | None,
    timeout_seconds: float,
    source_lang: str | None,
    target_lang: str | None,
    enforce_tamil_output: bool = True,
    fallback_model_name: str = "facebook/nllb-200-distilled-600M",
) -> Translator:
    normalized_backend = backend.lower().strip()
    if normalized_backend == "remote":
        if not remote_translation_url:
            raise ValueError(
                "REMOTE_TRANSLATION_URL must be set when TRANSLATION_BACKEND=remote"
            )
        remote_translator = RemoteTranslator(
            base_url=remote_translation_url,
            timeout_seconds=timeout_seconds,
            source_lang=source_lang,
            target_lang=target_lang,
        )

        if enforce_tamil_output and _is_tamil_target(target_lang):
            return TamilEnforcingTranslator(
                primary=remote_translator,
                fallback_factory=lambda: HuggingFaceTranslator(
                    model_name=fallback_model_name,
                    source_lang="eng_Latn",
                    target_lang="tam_Taml",
                ),
            )

        return remote_translator

    return HuggingFaceTranslator(
        model_name=model_name,
        source_lang=source_lang,
        target_lang=target_lang,
    )
