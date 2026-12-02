# Document Chat (FastAPI + Postgres/pgvector)

Chat app with saved conversations, document Q&A (RAG), streaming answers and
multilingual voice. Backend is Python; the web page is plain HTML/JS served by
FastAPI, so there is nothing to learn or install for the frontend.

## Run locally

```bash
# 1. Database (needs Docker)
docker compose up -d

# 2. Python environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Settings
cp .env.example .env               # then put your Groq key in .env

# 4. Start
uvicorn app.main:app --reload
```

Open http://localhost:8000. API docs are at http://localhost:8000/docs.
The first document upload downloads the embedding model (a few hundred MB, once).

No Docker? Use a free Neon or Supabase Postgres (pgvector is available on both) and
set `DATABASE_URL=postgresql+psycopg://USER:PASS@HOST/DB?sslmode=require`.

## How it works

| Piece | File |
|---|---|
| Tables: conversations, messages, documents, chunks (vectors) | `app/models.py` |
| Read, chunk, embed, search documents | `app/rag.py` |
| Groq chat, follow-up rewriting, streaming | `app/llm.py` |
| Whisper speech-to-text, edge-tts text-to-speech, language detection | `app/voice.py` |
| All API routes | `app/main.py` |
| Web page | `static/index.html` |

- **Memory:** every message is saved in Postgres. The last 10 are sent to the model on
  each turn, so memory survives refreshes, restarts and model switches.
- **Documents** belong to a conversation and are stored as vectors in the same database.
- **Voice:** mic -> Whisper detects the language -> the answer comes back in that language
  and script -> edge-tts speaks it with a matching voice. Add more voices in `VOICES`.

## Known limits

- **No login yet.** Everyone who opens the app sees the same chats. Fine locally; add
  user accounts before putting it online.
- edge-tts uses Microsoft's free online voices without an official API. Good for
  learning and demos; use a paid TTS service for production.
- Scanned PDFs (images) have no text layer and need OCR first.
- `sentence-transformers` installs PyTorch, which is large. Small free hosting
  tiers may not have enough memory for it.


uvicorn app.main:app --reload