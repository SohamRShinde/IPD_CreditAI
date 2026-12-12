from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "CreditAI API"
    environment: str = "development"
    database_url: str = "sqlite:///./creditai.db"
    jwt_secret: str = "change-me-in-production"
    jwt_ttl_minutes: int = 480
    ml_service_url: str = "http://127.0.0.1:8001"
    ml_internal_token: str = "dev-internal-token"
    ml_timeout_s: float = 10.0
    identity_salt: str = "dev-identity-salt"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    seed_password: str = "creditai-dev"


@lru_cache
def get_settings() -> Settings:
    return Settings()
