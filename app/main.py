import json
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from . import images, llm, rag, voice
from .config import settings
from .db import SessionLocal, get_db, init_db
from .models import Conversation, Document, GeneratedImage, Message, now


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="RAG Chat", lifespan=lifespan)

IMG_RE = re.compile(r"\[\[image:[0-9a-f-]+\]\]")


# ---------- schemas ----------
class NewConversation(BaseModel):
    title: str | None = None
    model: str | None = None


class Rename(BaseModel):
    title: str


class ChatIn(BaseModel):
    message: str
    model: str | None = None
    spoken_language: str | None = None  # set when the question came from the mic


class SpeakIn(BaseModel):
    text: str
    language: str | None = None


def get_conv(db: Session, cid: uuid.UUID) -> Conversation:
    conv = db.get(Conversation, cid)
    if not conv:
        raise HTTPException(404, "Conversation not found")
    return conv


def doc_out(d: Document) -> dict:
    return {"id": str(d.id), "filename": d.filename, "n_chunks": d.n_chunks}


# ---------- models ----------
@app.get("/api/models")
def models():
    try:
        return {"models": llm.list_models(), "default": settings.default_model}
    except Exception as e:
        raise HTTPException(500, str(e))


# ---------- conversations ----------
@app.get("/api/conversations")
def list_conversations(db: Session = Depends(get_db)):
    rows = db.scalars(select(Conversation).order_by(Conversation.updated_at.desc())).all()
    return [{"id": str(c.id), "title": c.title, "updated_at": c.updated_at.isoformat()} for c in rows]


@app.post("/api/conversations")
def create_conversation(body: NewConversation | None = None, db: Session = Depends(get_db)):
    conv = Conversation(title=(body.title if body and body.title else "New chat"),
                        model=body.model if body else None)
    db.add(conv)
    db.commit()
    return {"id": str(conv.id), "title": conv.title}


@app.get("/api/conversations/{cid}")
def get_conversation(cid: uuid.UUID, db: Session = Depends(get_db)):
    conv = get_conv(db, cid)
    return {
        "id": str(conv.id),
        "title": conv.title,
        "model": conv.model,
        "messages": [
            {"id": m.id, "role": m.role, "content": m.content, "sources": m.sources or []}
            for m in conv.messages
        ],
        "documents": [doc_out(d) for d in conv.documents],
    }


@app.patch("/api/conversations/{cid}")
def rename_conversation(cid: uuid.UUID, body: Rename, db: Session = Depends(get_db)):
    conv = get_conv(db, cid)
    conv.title = body.title.strip()[:200] or conv.title
    db.commit()
    return {"id": str(conv.id), "title": conv.title}


@app.delete("/api/conversations/{cid}")
def delete_conversation(cid: uuid.UUID, db: Session = Depends(get_db)):
    db.delete(get_conv(db, cid))
    db.commit()
    return {"ok": True}


# ---------- documents ----------
@app.post("/api/conversations/{cid}/documents")
def upload_documents(cid: uuid.UUID, files: list[UploadFile], db: Session = Depends(get_db)):
    get_conv(db, cid)
    added, errors = [], []
    for f in files:
        data = f.file.read()
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            errors.append(f"{f.filename}: larger than {settings.max_upload_mb} MB")
            continue
        try:
            added.append(doc_out(rag.ingest(db, cid, f.filename or "file", data)))
        except Exception as e:
            db.rollback()
            errors.append(f"{f.filename}: {e}")
    return {"documents": added, "errors": errors}


@app.delete("/api/conversations/{cid}/documents/{doc_id}")
def delete_document(cid: uuid.UUID, doc_id: uuid.UUID, db: Session = Depends(get_db)):
    doc = db.get(Document, doc_id)
    if not doc or doc.conversation_id != cid:
        raise HTTPException(404, "Document not found")
    db.delete(doc)
    db.commit()
    return {"ok": True}


# ---------- chat (streamed) ----------
def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/conversations/{cid}/chat")
def chat(cid: uuid.UUID, body: ChatIn, db: Session = Depends(get_db)):
    conv = get_conv(db, cid)
    question = body.message.strip()
    if not question:
        raise HTTPException(400, "Message is empty")
    model = body.model or conv.model or settings.default_model

    # Memory comes from the database, so it survives refreshes and model changes
    rows = db.scalars(
        select(Message).where(Message.conversation_id == cid).order_by(Message.id.desc())
        .limit(settings.history_messages)
    ).all()
    history = [{"role": m.role, "content": IMG_RE.sub("[generated an image]", m.content)} for m in reversed(rows)]

    # Retrieval: rewrite follow-ups into a standalone query, then search this chat's documents
    sources: list[dict] = []
    has_docs = db.scalar(select(func.count(Document.id)).where(Document.conversation_id == cid))
    if has_docs:
        sources = rag.search(db, cid, llm.rewrite_query(model, history, question))

    db.add(Message(conversation_id=cid, role="user", content=question))
    conv.model = model
    conv.updated_at = now()
    if conv.title == "New chat":
        conv.title = question[:50]
    title = conv.title
    db.commit()

    system = llm.build_system(sources, body.spoken_language)

    def stream():
        parts: list[str] = []
        try:
            yield sse({"type": "sources", "sources": sources})
            for token in llm.stream_answer(model, system, history, question):
                parts.append(token)
                yield sse({"type": "token", "text": token})
        except Exception as e:
            yield sse({"type": "error", "message": str(e)})
        finally:
            # Own session: the request session is closed by the time streaming ends
            if parts:
                with SessionLocal() as s:
                    s.add(Message(conversation_id=cid, role="assistant",
                                  content="".join(parts), sources=sources))
                    c = s.get(Conversation, cid)
                    if c:
                        c.updated_at = now()
                    s.commit()
        yield sse({"type": "done", "title": title})

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------- voice ----------
@app.post("/api/voice/transcribe")
def transcribe(file: UploadFile, language: str | None = Form(None)):
    data = file.file.read()
    if not data:
        raise HTTPException(400, "Empty recording")
    try:
        text, lang = voice.transcribe(data, file.filename or "audio.webm", language)
    except Exception as e:
        raise HTTPException(500, f"Transcription failed: {e}")
    return {"text": text, "language": lang}


@app.post("/api/voice/speak")
async def speak(body: SpeakIn):
    try:
        audio = await voice.synthesize(body.text, body.language)
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(500, f"Speech failed: {type(e).__name__}: {e}")
    return Response(content=audio, media_type="audio/mpeg")


# ---------- images ----------
class ImageIn(BaseModel):
    prompt: str
    model: str | None = None


@app.post("/api/conversations/{cid}/image")
def make_image(cid: uuid.UUID, body: ImageIn, db: Session = Depends(get_db)):
    conv = get_conv(db, cid)
    prompt = body.prompt.strip()
    if not prompt:
        raise HTTPException(400, "Describe the image you want")
    model = body.model or conv.model or settings.default_model
    english = images.to_image_prompt(model, prompt)
    try:
        png = images.generate_image(english)
    except Exception as e:
        raise HTTPException(500, f"Image generation failed: {e}")
    img = GeneratedImage(conversation_id=cid, prompt=english, data=png)
    db.add(img)
    db.flush()
    db.add(Message(conversation_id=cid, role="user", content=prompt))
    db.add(Message(conversation_id=cid, role="assistant", content=f"[[image:{img.id}]]"))
    conv.updated_at = now()
    if conv.title == "New chat":
        conv.title = prompt[:50]
    db.commit()
    return {"id": str(img.id), "prompt": english, "title": conv.title}


@app.get("/api/images/{image_id}")
def get_image(image_id: uuid.UUID, db: Session = Depends(get_db)):
    img = db.get(GeneratedImage, image_id)
    if not img:
        raise HTTPException(404, "Image not found")
    media = "image/jpeg" if img.data[:3] == b"\xff\xd8\xff" else "image/png"
    return Response(content=img.data, media_type=media)


# ---------- frontend ----------
app.mount("/", StaticFiles(directory=Path(__file__).parent.parent / "static", html=True), name="static")