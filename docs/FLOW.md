# Translation Flow Documentation

This project uses retrieval-augmented translation:

1. User submits English text.
2. Query is embedded with Hugging Face sentence-transformers model.
3. FAISS vector store retrieves top-k relevant knowledge chunks.
4. Retrieved context terms are appended as hints.
5. Hugging Face translation model converts English to Tamil.
6. API responds with translated text and supporting contexts.

```mermaid
sequenceDiagram
    participant U as User
    participant F as Frontend
    participant A as FastAPI API
    participant V as FAISS Vector Store
    participant T as HF Translator

    U->>F: Enter English sentence
    F->>A: POST /api/translate {text}
    A->>V: Embed + top-k search
    V-->>A: Context chunks + scores
    A->>T: Translate with context prefix
    T-->>A: Tamil translation
    A-->>F: translated_text + contexts
    F-->>U: Render output
```
