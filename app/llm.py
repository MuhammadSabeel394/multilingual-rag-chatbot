"""Groq chat: model list, follow-up rewriting and streamed answers."""
from functools import lru_cache
from typing import Iterator

from groq import Groq

from .config import settings

SKIP = ("whisper", "tts", "guard", "prompt-", "compound", "orpheus", "allam")


@lru_cache(maxsize=1)
def client() -> Groq:
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")
    return Groq(api_key=settings.groq_api_key)


def list_models() -> list[str]:
    ids = [m.id for m in client().models.list().data]
    good = [i for i in ids if not any(s in i for s in SKIP)]
    return sorted(good, key=lambda i: (not i.startswith("llama"), i))


def build_system(sources: list[dict], spoken_language: str | None) -> str:
    system = (
        "You are a helpful, friendly AI assistant. "
        "Always reply in the same language and script the user used in their latest message "
        "(Urdu script for Urdu, Roman Urdu if they wrote Roman Urdu, and so on). "
        "Keep answers clear and concise."
    )
    if sources:
        blocks = []
        for i, s in enumerate(sources, 1):
            where = f"{s['filename']}, page {s['page']}" if s["page"] else s["filename"]
            blocks.append(f"[{i}] ({where})\n{s['text']}")
        system += (
            "\n\nDOCUMENT EXCERPTS:\n" + "\n\n".join(blocks) + "\n\n"
            "Base your answer on these excerpts and cite them only like [1] or [2], never in any other citation format. "
            "If the answer is not in the excerpts, say so in the user's language "
            "instead of guessing."
        )
    if spoken_language:
        system += (
            f"\n\nThe user is speaking by voice (language code: {spoken_language}). "
            "Reply in that language's native script, never romanized. "
            "Use short, natural spoken sentences with no markdown, lists or symbols, "
            "because your answer will be read aloud."
        )
    return system


def rewrite_query(model: str, history: list[dict], question: str) -> str:
    """Turn a follow-up like 'what about the second one?' into a standalone search query."""
    if not history:
        return question
    try:
        resp = client().chat.completions.create(
            model=model,
            temperature=0,
            max_tokens=120,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Rewrite the user's last message as one standalone search query, using the "
                        "conversation for context. Keep the same language. Output only the query."
                    ),
                },
                *history[-4:],
                {"role": "user", "content": question},
            ],
        )
        return (resp.choices[0].message.content or question).strip() or question
    except Exception:
        return question


def stream_answer(model: str, system: str, history: list[dict], question: str) -> Iterator[str]:
    messages = [{"role": "system", "content": system}, *history, {"role": "user", "content": question}]
    stream = client().chat.completions.create(
        model=model, messages=messages, temperature=0.5, stream=True
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content