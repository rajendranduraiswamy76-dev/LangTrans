# SETUP GUIDE - English to Tamil Language Translator

Follow these steps from your side to run and deploy the project.

## 1. Prerequisites

- Python 3.10+ installed
- Git installed and logged in
- Internet access for first-time Hugging Face model download

## 2. Open Project

- Open folder: LangTrans

## 3. Create Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## 4. Install Dependencies

```powershell
pip install -r requirements.txt
```

## 5. Optional Environment Settings

Copy .env.example to .env and adjust values if required:

```powershell
Copy-Item .env.example .env
```

Variables:
- RAG_BACKEND
- TRANSLATION_BACKEND
- TRANSLATION_MODEL
- TRANSLATION_SOURCE_LANG
- TRANSLATION_TARGET_LANG
- ENFORCE_TAMIL_OUTPUT
- FALLBACK_TRANSLATION_MODEL
- REMOTE_TRANSLATION_URL
- REMOTE_TRANSLATION_TIMEOUT_SECONDS
- REMOTE_RAG_URL
- REMOTE_RAG_TIMEOUT_SECONDS
- EMBEDDING_MODEL
- TOP_K
- MIN_CONTEXT_SCORE
- MAX_INPUT_CHARS

Recommended default values:
- RAG_BACKEND=local
- TRANSLATION_BACKEND=local
- TRANSLATION_MODEL=facebook/nllb-200-distilled-600M
- TRANSLATION_SOURCE_LANG=eng_Latn
- TRANSLATION_TARGET_LANG=tam_Taml
- ENFORCE_TAMIL_OUTPUT=true
- FALLBACK_TRANSLATION_MODEL=facebook/nllb-200-distilled-600M
- REMOTE_TRANSLATION_URL=
- REMOTE_TRANSLATION_TIMEOUT_SECONDS=60
- REMOTE_RAG_URL=
- REMOTE_RAG_TIMEOUT_SECONDS=60
- EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
- MIN_CONTEXT_SCORE=0.3

For Google Colab-based translation + retrieval, see [COLAB_SETUP.md](COLAB_SETUP.md) and set `TRANSLATION_BACKEND=remote` and `RAG_BACKEND=remote`.

## 6. Run the App

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open: http://127.0.0.1:8000

## 7. Run Tests

```powershell
pytest -q
```

## 8. Push to GitHub

Repository URL:
https://github.com/rajendranduraiswamy76-dev/LangTrans.git

Commands:

```powershell
git init
git branch -M main
git remote add origin https://github.com/rajendranduraiswamy76-dev/LangTrans.git
git add .
git commit -m "Initial implementation: English to Tamil translator with Hugging Face + FAISS RAG"
git push -u origin main
```

If authentication fails:
- Sign in to GitHub in VS Code
- Or use a Personal Access Token when prompted
- Re-run git push -u origin main

## 9. Troubleshooting

- If torch install fails, ensure Python version is supported and retry pip install.
- If model download is slow, run once and wait for cache completion.
- If you get "model identifier not found" for `Helsinki-NLP/opus-mt-en-ta`, update your `.env` to `TRANSLATION_MODEL=facebook/nllb-200-distilled-600M` and reinstall dependencies with `pip install -r requirements.txt`.
- If port 8000 is busy:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8001
```
