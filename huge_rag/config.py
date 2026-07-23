from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://huge:huge@localhost:5432/huge_rag"
    llm_provider: str = "openai_compatible"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_timeout_seconds: float = 90.0
    llm_max_tokens: int = Field(default=16_384, ge=256, le=64_000)
    anthropic_api_version: str = "2023-06-01"
    api_base_url: str = "http://localhost:8000"
    ncbi_email: str = ""
    ncbi_api_key: str = ""
    embedding_device: str = "cpu"
    embedding_dimension: int = 768
    query_encoder: str = "ncbi/MedCPT-Query-Encoder"
    article_encoder: str = "ncbi/MedCPT-Article-Encoder"
    cross_encoder: str = "ncbi/MedCPT-Cross-Encoder"
    retrieval_candidates: int = Field(default=25, ge=1, le=100)
    rerank_candidates: int = Field(default=20, ge=1, le=100)
    evidence_limit: int = Field(default=8, ge=1, le=20)
    stale_after_days: int = Field(default=30, ge=1)
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
