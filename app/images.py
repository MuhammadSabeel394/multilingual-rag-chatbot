"""Image generation through Hugging Face Inference Providers."""
import base64
import io

import httpx
from huggingface_hub import InferenceClient

from .config import settings
from .llm import client as groq_client


def to_image_prompt(model: str, text: str) -> str:
    """Translate any language into a detailed English image prompt (image models prefer English)."""
    try:
        r = groq_client().chat.completions.create(
            model=model,
            temperature=0.4,
            max_tokens=200,
            messages=[
                {"role": "system", "content": (
                    "Translate the user's request into English if needed, then turn it into one "
                    "vivid, detailed text-to-image prompt (subject, style, lighting, composition). "
                    "Output only the prompt.")},
                {"role": "user", "content": text},
            ],
        )
        return (r.choices[0].message.content or text).strip() or text
    except Exception:
        return text


def _cloudflare(prompt: str) -> bytes:
    url = (f"https://api.cloudflare.com/client/v4/accounts/{settings.cloudflare_account_id}"
           f"/ai/run/{settings.cloudflare_image_model}")
    r = httpx.post(
        url,
        headers={"Authorization": f"Bearer {settings.cloudflare_api_token}"},
        json={"prompt": prompt[:2000], "steps": 4},
        timeout=120,
    )
    if r.status_code != 200:
        raise RuntimeError(f"Cloudflare error {r.status_code}: {r.text[:300]}")
    data = r.json()
    b64 = (data.get("result") or {}).get("image")
    if not b64:
        raise RuntimeError(f"Cloudflare returned no image: {str(data)[:300]}")
    return base64.b64decode(b64)


def _huggingface(prompt: str) -> bytes:
    client = InferenceClient(token=settings.hf_token)
    image = client.text_to_image(prompt, model=settings.image_model)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def generate_image(prompt: str) -> bytes:
    """Free Cloudflare Workers AI first; Hugging Face if only that token is set."""
    if settings.cloudflare_account_id and settings.cloudflare_api_token:
        return _cloudflare(prompt)
    if settings.hf_token:
        return _huggingface(prompt)
    raise RuntimeError(
        "No image provider is set. Add CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN to your .env file."
    )