"""Document ingestion (read -> chunk -> embed -> pgvector) and retrieval."""
import io
import uuid
from functools import lru_cache

from docx import Document as DocxFile
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import settings
from .models import Chunk, Document


@lru_cache(maxsize=1)
def _embedder():
    # Loaded once, then reused (the old app reloaded it on every click)
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embedding_model)


def embed(texts: list[str]) -> list[list[float]]:
    return _embedder().encode(texts, normalize_embeddings=True, batch_size=32).tolist()


def extract_pages(filename: str, data: bytes) -> list[tuple[int | None, str]]:
    name = filename.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if name.endswith(".docx"):
        doc = DocxFile(io.BytesIO(data))
        return [(None, "\n".join(p.text for p in doc.paragraphs))]
    if name.endswith((".txt", ".md")):
        return [(None, data.decode("utf-8", errors="replace"))]
    raise ValueError("Unsupported file type. Use PDF, DOCX, TXT or MD.")


def ingest(db: Session, conversation_id: uuid.UUID, filename: str, data: bytes) -> Document:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    pieces: list[tuple[int | None, str]] = []
    for page, text in extract_pages(filename, data):
        for part in splitter.split_text(text):
            if part.strip():
                pieces.append((page, part))
    if not pieces:
        raise ValueError("No readable text found (a scanned PDF needs OCR first).")

    vectors = embed([p[1] for p in pieces])
    doc = Document(conversation_id=conversation_id, filename=filename, n_chunks=len(pieces))
    db.add(doc)
    db.flush()
    db.add_all(
        Chunk(
            document_id=doc.id,
            conversation_id=conversation_id,
            page=page,
            content=text,
            embedding=vec,
        )
        for (page, text), vec in zip(pieces, vectors)
    )
    db.commit()
    return doc


def search(db: Session, conversation_id: uuid.UUID, query: str, k: int | None = None) -> list[dict]:
    qvec = embed([query])[0]
    dist = Chunk.embedding.cosine_distance(qvec)
    rows = db.execute(
        select(Chunk, Document.filename, dist.label("dist"))
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.conversation_id == conversation_id)
        .order_by(dist)
        .limit(k or settings.retrieval_k)
    ).all()
    return [
        {"filename": fn, "page": c.page, "text": c.content, "score": round(1 - d, 3)}
        for c, fn, d in rows
    ]
