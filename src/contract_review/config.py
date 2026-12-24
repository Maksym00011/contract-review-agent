from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="CR_", extra="ignore")

    llm_provider: Literal["claude", "gemini"] = "claude"
    # Claude credentials are resolved by the Anthropic SDK itself, never stored here.
    llm_model: str = "claude-opus-5-5"
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    llm_max_tokens: int = 16_000
    llm_concurrency: int = 5
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_requests_per_minute: int = 5  # raise it on a paid plan
    gemini_api_key: SecretStr | None = Field(None, validation_alias="GEMINI_API_KEY")

    # Retrieval. "offline" needs no model download and is meant for tests and CI.
    embedder: Literal["fastembed", "offline"] = "fastembed"
    dense_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    model_cache: str = ".data/models"
    model_threads: int | None = None  # default: all cores
    search_mode: Literal["dense", "sparse", "hybrid"] = "hybrid"
    rerank: bool = True
    rewrite_questions: bool = True  # one more model call per question
    candidates: int = 20
    top_k: int = 10

    # Without a URL, Qdrant runs embedded and keeps its data in qdrant_path.
    qdrant_url: str | None = None
    qdrant_path: str = ".data/qdrant"

    max_upload_mb: int = 20
