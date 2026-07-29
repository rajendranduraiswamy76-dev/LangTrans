# English to Tamil Language Translator

A clean and simple web app that translates English text to Tamil using Hugging Face models, with RAG-style context retrieval from a local vector index.

## Features

- FastAPI backend with JSON API and web UI
- White and red themed responsive interface
- Hugging Face translation model for English -> Tamil
- RAG-inspired retrieval pipeline with FAISS vector search
- Seed knowledge base for domain-aware context hints
- Automated tests for API validation and retrieval relevance

## Architecture

```mermaid
flowchart TD
    A[User enters English text] --> B[Frontend sends POST /api/translate]
    B --> C[FastAPI validates request]
    C --> D[Embed query with sentence-transformers]
    D --> E[Search FAISS vector index top-k]
    E --> F[Assemble retrieved context hints]
    F --> G[Hugging Face translation pipeline]
    G --> H[Return Tamil translation + contexts]
    H --> I[Frontend renders result]
```

## Project Structure

- app/main.py: FastAPI app, routes, and web page serving
- app/services/pipeline.py: retrieval + translation orchestration
- app/rag/vector_store.py: FAISS index and search logic
- data/knowledge_base.json: seed RAG knowledge chunks
- tests/test_api.py: API tests and validation checks
- tests/test_vector_store.py: vector retrieval relevance test
- SETUP.md: complete setup and push instructions

## Run

1. Create and activate a virtual environment.
2. Install dependencies from requirements.txt.
3. Start app:

```bash
uvicorn app.main:app --reload
```

4. Open http://127.0.0.1:8000

## Test

```bash
pytest -q
```
