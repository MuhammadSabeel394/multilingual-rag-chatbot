from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://rag:rag@localhost:5432/ragchat"
    groq_api_key: str = ""
    default_model: str = "llama-3.3-70b-versatile"
    stt_model: str = "whisper-large-v3"
    hf_token: str = ""
    cloudflare_account_id: str = ""
    cloudflare_api_token: str = ""
    cloudflare_image_model: str = "@cf/black-forest-labs/flux-1-schnell"
    image_model: str = "black-forest-labs/FLUX.1-schnell"

    # Multilingual embedding model (50+ languages incl. Urdu), 384 dimensions
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_dim: int = 384

    history_messages: int = 10   # past messages sent to the model as memory
    retrieval_k: int = 5         # chunks retrieved per question
    chunk_size: int = 800
    chunk_overlap: int = 100
    max_upload_mb: int = 20


settings = Settings()