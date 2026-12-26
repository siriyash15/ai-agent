"""Application configuration separated from business logic."""

from __future__ import annotations

import os
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "0.0.0.0"
    port: int = 8000
    app_env: str = "development"
    log_level: str = "INFO"

    # Database (Firebase Cloud Firestore)
    google_application_credentials: str = ""
    firebase_service_account_json: str = ""
    firebase_project_id: str = ""
    firestore_emulator_host: str = ""
    use_inmemory_db: bool = False

    # LLM
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # IndicConformer STT
    indic_conformer_mode: str = "fallback_hybrid"  # local | remote | fallback_hybrid
    indic_conformer_model_id: str = "ai4bharat/indic-conformer-600m-multilingual"
    indic_conformer_model: str = ""  # optional alias for INDIC_CONFORMER_MODEL
    indic_conformer_endpoint: str = ""
    indic_conformer_api_token: str = ""
    indic_conformer_device: str = "cpu"
    indic_conformer_timeout_seconds: float = 30.0
    max_audio_file_bytes: int = 25 * 1024 * 1024
    hf_token: str = ""

    @property
    def effective_indic_model(self) -> str:
        return self.indic_conformer_model or self.indic_conformer_model_id

    # Security & Orders
    token_secret: str = "twiggy-genie-dev-secret-key"
    confirmation_ttl_seconds: int = 300
    high_value_order_threshold: float = 2000.0

    # CORS
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
