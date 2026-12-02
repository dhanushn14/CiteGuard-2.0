"""Validated configuration shared by services and command-line evaluation."""
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / '.env', env_file_encoding='utf-8', extra='ignore',
        env_ignore_empty=True,
    )
    groq_api_key: SecretStr = SecretStr('')
    groq_timeout_seconds: float = Field(default=5, gt=0, le=30)
    crossref_enabled: bool = True
    api_contact_email: str = 'citeguard@example.com'
    crossref_timeout_seconds: float = Field(default=3, gt=0, le=10)
    openalex_enabled: bool = True
    arxiv_enabled: bool = True
    openalex_api_key: SecretStr = SecretStr('')
    semantic_scholar_enabled: bool = True
    semantic_scholar_api_key: SecretStr = SecretStr('')
    europepmc_enabled: bool = True
    unpaywall_enabled: bool = True
    provider_timeout_seconds: float = Field(default=8, gt=0, le=60)
    identification_cache_days: int = Field(default=7, ge=0)
    source_timeout_seconds: float = Field(default=15, gt=0, le=60)
    source_max_bytes: int = Field(default=25 * 1024 * 1024, gt=0, le=100 * 1024 * 1024)
    source_concurrency: int = Field(default=3, ge=1, le=5)
    source_max_retries: int = Field(default=2, ge=0, le=4)
    source_backoff_seconds: float = Field(default=0.5, ge=0, le=10)
    citeguard_mode: Literal['neural', 'baseline'] = 'neural'
    citeguard_allow_download: bool = False
    # local = torch/transformers; groq = hosted LLM judge, no native DLLs; auto = local, else groq if a key exists.
    citeguard_nli_backend: Literal['local', 'groq', 'nvidia', 'auto'] = 'local'
    groq_nli_model: str = 'qwen/qwen3.8-27b'
    nvidia_api_key: SecretStr = SecretStr('')
    nvidia_model: str = 'nvidia/nemotron-3-ultra-550b-a55b'
    nvidia_timeout_seconds: float = Field(default=15, gt=0, le=60)
    # Honour HTTP(S)_PROXY and system CA settings when downloading sources (managed networks need this).
    source_trust_env: bool = True


def get_settings() -> Settings:
    return Settings()
