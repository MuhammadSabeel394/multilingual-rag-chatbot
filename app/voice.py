"""Speech to text (Groq Whisper) and text to speech (edge-tts), multilingual."""
import os
import re
import tempfile

import edge_tts
from langdetect import DetectorFactory, detect

from .config import settings
from .llm import client

DetectorFactory.seed = 0

# Whisper returns full language names; we use short codes everywhere else
WHISPER_LANG = {
    "english": "en", "urdu": "ur", "hindi": "hi", "arabic": "ar", "spanish": "es",
    "french": "fr", "german": "de", "turkish": "tr", "persian": "fa", "bengali": "bn",
    "portuguese": "pt", "russian": "ru", "chinese": "zh", "japanese": "ja",
    "korean": "ko", "italian": "it", "indonesian": "id",
}

VOICES = {
    "en": "en-US-AriaNeural", "ur": "ur-PK-UzmaNeural", "hi": "hi-IN-SwaraNeural",
    "ar": "ar-SA-ZariyahNeural", "es": "es-ES-ElviraNeural", "fr": "fr-FR-DeniseNeural",
    "de": "de-DE-KatjaNeural", "tr": "tr-TR-EmelNeural", "fa": "fa-IR-DilaraNeural",
    "bn": "bn-BD-NabanitaNeural", "pt": "pt-BR-FranciscaNeural", "ru": "ru-RU-SvetlanaNeural",
    "zh": "zh-CN-XiaoxiaoNeural", "ja": "ja-JP-NanamiNeural", "ko": "ko-KR-SunHiNeural",
    "it": "it-IT-ElsaNeural", "id": "id-ID-GadisNeural",
}

URDU_ONLY_LETTERS = set("ٹڈڑںےھۓ")


def transcribe(data: bytes, filename: str, language: str | None = None) -> tuple[str, str | None]:
    kwargs = dict(
        file=(filename, data),
        model=settings.stt_model,
        response_format="verbose_json",
        temperature=0,
    )
    if language:
        kwargs["language"] = language
    result = client().audio.transcriptions.create(**kwargs)
    name = getattr(result, "language", None) or (getattr(result, "model_extra", None) or {}).get("language")
    return (result.text or "").strip(), WHISPER_LANG.get((name or "").lower(), language)


def detect_language(text: str) -> str:
    arabic = sum(1 for c in text if "\u0600" <= c <= "\u06ff")
    letters = sum(1 for c in text if c.isalpha()) or 1
    if arabic / letters > 0.3:
        return "ur" if any(c in URDU_ONLY_LETTERS for c in text) else "ar"
    if sum(1 for c in text if "\u0900" <= c <= "\u097f") / letters > 0.3:
        return "hi"
    try:
        code = detect(text)
    except Exception:
        return "en"
    return "zh" if code.startswith("zh") else code


def clean_for_speech(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"\[\d+\]|【[^】]*】", "", text)  # citation markers like [1]
    text = re.sub(r"[*_`#>]+", "", text)         # markdown symbols
    return re.sub(r"\s+", " ", text).strip()[:3000]


async def synthesize(text: str, language: str | None = None) -> bytes:
    text = clean_for_speech(text)
    if not text:
        raise ValueError("Nothing to speak.")
    voice = VOICES.get(language or detect_language(text), VOICES["en"])
    fd, path = tempfile.mkstemp(suffix=".mp3")
    os.close(fd)
    try:
        await edge_tts.Communicate(text, voice).save(path)
        with open(path, "rb") as f:
            return f.read()
    finally:
        try:
            os.remove(path)
        except OSError:
            pass