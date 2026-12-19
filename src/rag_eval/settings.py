"""Configuration via environment (prefix ``RAG_EVAL_``).

A ``.env`` file is NOT read implicitly (a checkout in CI may be untrusted). Pass ``--env-file
PATH`` or set ``RAG_EVAL_LOAD_DOTENV=1`` to load ``./.env``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_EVAL_", env_file=None, extra="ignore", env_ignore_empty=True
    )

    judge_provider: Literal["fake", "anthropic", "openai"] = "fake"
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    judge_model: str | None = None
    judge_max_retries: int = Field(default=2, ge=0, le=5)
    judge_timeout_s: float = Field(default=60.0, gt=0)

    http_timeout_s: float = Field(default=30.0, gt=0)
    http_deadline_s: float = Field(default=60.0, gt=0)  # total wall-clock cap per request
    run_deadline_s: float | None = Field(default=None, gt=0)  # optional cap for a whole run
    http_max_response_bytes: int = Field(default=2_000_000, gt=0)
    http_bearer_token: SecretStr | None = None

    max_dataset_bytes: int = Field(default=5_000_000, gt=0)
    max_dataset_items: int = Field(default=5_000, gt=0)

    price_in_per_1k: float = Field(default=0.0, ge=0)
    price_out_per_1k: float = Field(default=0.0, ge=0)

    seed: int = 0
    log_level: str = "WARNING"


def load_settings(env_file: str | None = None) -> Settings:
    """Build Settings, reading a dotenv file only when explicitly requested."""
    if env_file is None and os.environ.get("RAG_EVAL_LOAD_DOTENV") == "1":
        env_file = ".env"
    if env_file is not None and not Path(env_file).is_file():
        raise ValueError(f"env file not found: {env_file}")
    return Settings(_env_file=env_file)  # type: ignore[call-arg]
