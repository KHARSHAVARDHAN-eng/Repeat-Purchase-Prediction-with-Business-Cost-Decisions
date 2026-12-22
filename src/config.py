"""Application configuration loaded from environment variables and optional .env files."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE: Path = PROJECT_ROOT / ".env"

_ENV_FIELD_MAP: dict[str, str] = {
    "DATABASE_URL": "database_url",
    "MLFLOW_TRACKING_URI": "mlflow_tracking_uri",
    "HORIZON_DAYS": "horizon_days",
}


def parse_env_file(env_file: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE pairs from a dotenv file."""
    values: dict[str, str] = {}
    if not env_file.is_file():
        return values

    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        value = raw_value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            values[key] = value
    return values


class Settings(BaseModel):
    """Typed runtime settings for repeat-purchase prediction and decisions."""

    model_config = ConfigDict(frozen=True)

    database_url: str = Field(
        default="postgresql+psycopg://postgres:postgres@localhost:5432/repeat_purchase",
        min_length=1,
    )
    mlflow_tracking_uri: str = Field(
        default="sqlite:///mlflow.db",
        min_length=1,
    )
    horizon_days: int = Field(default=30, gt=0)

    @classmethod
    def from_env(cls, env_file: Path | None = DEFAULT_ENV_FILE) -> Settings:
        """Load settings from an optional dotenv file with os.environ taking precedence."""
        merged: dict[str, str] = {}
        if env_file is not None:
            merged.update(parse_env_file(env_file))

        for env_key in _ENV_FIELD_MAP:
            if env_key in os.environ:
                merged[env_key] = os.environ[env_key]

        kwargs = {
            field_name: merged[env_key]
            for env_key, field_name in _ENV_FIELD_MAP.items()
            if env_key in merged
        }
        return cls(**kwargs)


def load_settings(env_file: Path | None = DEFAULT_ENV_FILE) -> Settings:
    """Convenience loader returning validated Settings."""
    return Settings.from_env(env_file=env_file)
