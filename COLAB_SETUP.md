# Colab Setup

Use this when you want translation and retrieval (RAG) to run on Google Colab instead of your local machine.

## 1. Goal

- Keep the local FastAPI app and white/red UI in this project.
- Move translation model inference and vector retrieval to Colab.
- The local app will call the Colab URL for translation and retrieval.

## 2. In Google Colab

Create a new notebook and run these cells.

### Install packages

```python
!pip install fastapi uvicorn transformers sentencepiece torch pyngrok sentence-transformers faiss-cpu
```

### Configure ngrok authentication (required)

1. Sign up: https://dashboard.ngrok.com/signup
2. Copy your authtoken: https://dashboard.ngrok.com/get-started/your-authtoken
3. In Colab, run:

```python
from pyngrok import ngrok
ngrok.set_auth_token("<PASTE_YOUR_NGROK_AUTHTOKEN>")
```

### Upload or paste the service code

Option A:
- Upload [colab/translation_service.py](colab/translation_service.py) into Colab.
- Upload [data/knowledge_base.json](data/knowledge_base.json) into the same Colab working directory as `translation_service.py`.

Option B:
- Paste the file contents manually into a file named `translation_service.py`.
- Paste your knowledge base JSON into a file named `knowledge_base.json`.

Important:
- If you previously ran older notebook cells, click Runtime -> Restart runtime, then rerun all cells from the top.

### Start the API and expose it

```python
from pyngrok import ngrok
import threading
import uvicorn
from translation_service import app

# ngrok auth is required once per fresh runtime session.
ngrok.set_auth_token("<PASTE_YOUR_NGROK_AUTHTOKEN>")

public_url = ngrok.connect(8000)
print("COLAB_API_URL=", public_url.public_url)

thread = threading.Thread(
    target=lambda: uvicorn.run(app, host="0.0.0.0", port=8000),
    daemon=True,
)
thread.start()
```

Keep the notebook running.

## 3. In your local project

Update `.env`:

```env
TRANSLATION_BACKEND=remote
RAG_BACKEND=remote
REMOTE_TRANSLATION_URL=<paste your COLAB_API_URL here>
REMOTE_RAG_URL=<paste your COLAB_API_URL here>
TRANSLATION_MODEL=facebook/nllb-200-distilled-600M
TRANSLATION_SOURCE_LANG=eng_Latn
TRANSLATION_TARGET_LANG=tam_Taml
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
TOP_K=3
MIN_CONTEXT_SCORE=0.2
MAX_INPUT_CHARS=500
REMOTE_TRANSLATION_TIMEOUT_SECONDS=60
REMOTE_RAG_TIMEOUT_SECONDS=60
```

## 4. Start the local app

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8001
```

Open:
- http://127.0.0.1:8001

## 5. Notes

- Translation and retrieval both run in Colab.
- Local app now acts as UI + API orchestrator and calls Colab for `/translate` and `/retrieve`.
- If the Colab session stops, translation requests will fail until you restart it.
- If you see `ERR_NGROK_4018`, ngrok authentication was not configured for the current runtime. Re-run the auth token cell and then reconnect.
