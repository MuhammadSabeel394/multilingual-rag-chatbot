# Multilingual RAG Chatbot

A chat app that answers questions from your own documents, listens and speaks in many languages, remembers every conversation, and can generate images. Built with FastAPI, PostgreSQL (pgvector) and Groq. The web page is plain HTML and JavaScript served by the backend, so there is no frontend build step.

## Screenshots

![Chat answering from a document with cited sources](docs/screenshot-1.png)
![Voice input and spoken reply](docs/screenshot-2.png)
![image generate by chatbot](docs/screenshot-3.png)

## Features

- **Chat with your documents (RAG).** Upload PDF, DOCX, TXT or MD files and ask questions. Answers cite their sources, with file name and page number.
- **Voice in and out.** Press the mic and speak. The language is detected automatically, the answer comes back in the same language and script, and it can be read aloud with a matching voice.
- **Saved conversations.** Every chat and message is stored in PostgreSQL. History survives refreshes, restarts and model changes, and past chats appear in a sidebar.
- **Follow-up aware search.** Short follow-up questions are rewritten into standalone queries before searching, so "what about the second one?" still finds the right passage.
- **Image generation.** Describe a picture in any language. The request is turned into a detailed English prompt and sent to an image model. Plain requests like "generate a picture of..." are detected automatically.
- **Streaming answers.** Text appears token by token.
- **Model picker.** Choose any chat model available on your Groq account.
- **Right-to-left text** displays correctly.

## Tech stack

| Part | Technology |
|---|---|
| Backend | FastAPI, SQLAlchemy 2 |
| Database | PostgreSQL with the pgvector extension (Neon or local Docker) |
| Language model | Groq (chat completions) |
| Speech to text | Groq Whisper |
| Text to speech | edge-tts |
| Embeddings | sentence-transformers (multilingual MiniLM, 384 dimensions) |
| Image generation | Cloudflare Workers AI (FLUX.1 schnell), Hugging Face as optional fallback |
| Frontend | One HTML file with vanilla JavaScript |

## How it works

```
Browser ──► FastAPI ──► Groq (chat, Whisper)
               │
               ├──► PostgreSQL: conversations, messages, documents, vector chunks, images
               ├──► sentence-transformers: embeddings for search
               ├──► edge-tts: spoken replies
               └──► Cloudflare Workers AI: images
```

1. **Upload:** a document is read, split into chunks, embedded, and stored as vectors in PostgreSQL, linked to the conversation.
2. **Ask:** the question is rewritten using recent history, the closest chunks are retrieved with cosine similarity, and the model answers using them.
3. **Remember:** the last 10 messages are loaded from the database on every turn, so memory does not depend on the browser.
4. **Speak:** the recording is transcribed by Whisper, the answer is generated in the detected language, and edge-tts reads it with a matching voice.

## Quick start

**Requirements:** Python 3.10 or newer, a Groq API key, and a PostgreSQL database with pgvector.

### 1. Get the code

```bash
git clone https://github.com/MuhammadSabeel394/multilingual-rag-chatbot.git
cd multilingual-rag-chatbot
```

### 2. Create a database

Pick one:

- **Neon (no install, free tier):** create a project at neon.tech and copy the connection string. Change the start from `postgresql://` to `postgresql+psycopg://`.
- **Docker (local):** run `docker compose up -d`, then use `postgresql+psycopg://rag:rag@localhost:5432/ragchat`.

The app creates the pgvector extension and all tables on first start.

### 3. Install

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Mac / Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

The install is large because sentence-transformers brings PyTorch. The first document upload also downloads the embedding model (a few hundred MB, once).

### 4. Configure

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

Open `.env` and fill in your values (see the table below). Never commit this file.

### 5. Run

```bash
uvicorn app.main:app --reload
```

Open http://localhost:8000. Interactive API docs are at http://localhost:8000/docs.

## Environment variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Key from console.groq.com, used for chat and Whisper |
| `DATABASE_URL` | Yes | `postgresql+psycopg://USER:PASS@HOST/DB?sslmode=require` |
| `CLOUDFLARE_ACCOUNT_ID` | For images | Your Cloudflare account ID |
| `CLOUDFLARE_API_TOKEN` | For images | Token with Workers AI permission |
| `HF_TOKEN` | Optional | Hugging Face fallback if Cloudflare is not set (may need paid credits) |
| `DEFAULT_MODEL` | No | Default chat model, e.g. `llama-3.3-70b-versatile` |

Other settings (chunk size, number of retrieved chunks, history length, upload limit, embedding model) can be changed in `app/config.py` or through environment variables of the same name.

## Project structure

```
.
├── app/
│   ├── main.py        # API routes and streaming chat
│   ├── models.py      # Database tables
│   ├── db.py          # Engine and session setup
│   ├── config.py      # Settings
│   ├── rag.py         # Read, chunk, embed and search documents
│   ├── llm.py         # Groq chat, query rewriting, streaming
│   ├── voice.py       # Speech to text, text to speech, language detection
│   └── images.py      # Image generation
├── static/
│   └── index.html     # The web interface
├── docker-compose.yml # Local PostgreSQL with pgvector
├── requirements.txt
└── .env.example
```

## API overview

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/models` | List available chat models |
| GET / POST | `/api/conversations` | List or create conversations |
| GET / PATCH / DELETE | `/api/conversations/{id}` | Open, rename or delete a conversation |
| POST | `/api/conversations/{id}/documents` | Upload documents |
| DELETE | `/api/conversations/{id}/documents/{doc_id}` | Remove a document |
| POST | `/api/conversations/{id}/chat` | Streamed answer (server-sent events) |
| POST | `/api/conversations/{id}/image` | Generate an image |
| POST | `/api/voice/transcribe` | Speech to text |
| POST | `/api/voice/speak` | Text to speech |

## Known limitations

- **No user accounts yet.** Everyone who can open the app sees the same chats. Run it locally, or add authentication before deploying publicly.
- **Scanned PDFs** have no text layer and need OCR before upload.
- **edge-tts** uses Microsoft's free online voices through an unofficial interface. It is fine for demos and learning, but a paid text-to-speech service is safer for production.
- **Memory use:** PyTorch and the embedding model need a few hundred MB of RAM, which can be too much for very small free hosting plans.
- **Free image limits:** Cloudflare's free tier has a daily allowance, after which image requests fail until it resets.

## Roadmap

- [ ] User accounts and per-user chats
- [ ] Deployment guide
- [ ] Hands-free voice mode (automatic stop and reply)
- [ ] OCR for scanned documents
- [ ] Export and rename chats, stop-generation button

## Security note

Keep API keys and database passwords in `.env` only. The file is listed in `.gitignore`. If a key is ever committed by mistake, treat it as leaked and create a new one.