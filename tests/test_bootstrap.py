"""Phase 0 bootstrap smoke tests."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config import PROJECT_ROOT, Settings, load_settings, parse_env_file

EXPECTED_SUBPACKAGES = [
    "src",
    "src.config",
    "src.data",
    "src.models",
    "src.decision",
    "src.monitoring",
    "src.api",
]

EXPECTED_DEPENDENCIES = [
    "pandas",
    "numpy",
    "scikit-learn",
    "lightgbm",
    "xgboost",
    "optuna",
    "shap",
    "mlflow",
    "fastapi",
    "uvicorn",
    "pydantic",
    "sqlalchemy",
    "psycopg",
    "pytest",
]

EXPECTED_IMPORT_MODULES = [
    "pandas",
    "numpy",
    "sklearn",
    "lightgbm",
    "xgboost",
    "optuna",
    "shap",
    "mlflow",
    "fastapi",
    "uvicorn",
    "pydantic",
    "sqlalchemy",
    "psycopg",
    "pytest",
]


def test_project_layout_exists() -> None:
    expected_paths = [
        PROJECT_ROOT / "src" / "config.py",
        PROJECT_ROOT / "src" / "data",
        PROJECT_ROOT / "src" / "models",
        PROJECT_ROOT / "src" / "decision",
        PROJECT_ROOT / "src" / "monitoring",
        PROJECT_ROOT / "src" / "api",
        PROJECT_ROOT / "tests",
        PROJECT_ROOT / "scripts",
        PROJECT_ROOT / "pyproject.toml",
        PROJECT_ROOT / ".env.example",
        PROJECT_ROOT / "README.md",
    ]
    for path in expected_paths:
        assert path.exists(), f"Missing expected path: {path}"


@pytest.mark.parametrize("module_name", EXPECTED_SUBPACKAGES)
def test_subpackages_are_importable(module_name: str) -> None:
    module = importlib.import_module(module_name)
    assert module is not None


def test_env_example_contains_required_keys() -> None:
    env_values = parse_env_file(PROJECT_ROOT / ".env.example")
    assert "DATABASE_URL" in env_values and env_values["DATABASE_URL"]
    assert "MLFLOW_TRACKING_URI" in env_values and env_values["MLFLOW_TRACKING_URI"]
    assert env_values.get("HORIZON_DAYS") == "30"


def test_settings_defaults_dotenv_and_env_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for key in ("DATABASE_URL", "MLFLOW_TRACKING_URI", "HORIZON_DAYS"):
        monkeypatch.delenv(key, raising=False)

    defaults = load_settings(env_file=None)
    assert isinstance(defaults, Settings)
    assert defaults.horizon_days == 30
    assert defaults.database_url.startswith("postgresql+psycopg://")
    assert defaults.mlflow_tracking_uri

    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "\n".join(
            [
                "DATABASE_URL=postgresql+psycopg://user:pass@db:5432/custom",
                "MLFLOW_TRACKING_URI=http://localhost:5000",
                "HORIZON_DAYS=45",
            ]
        ),
        encoding="utf-8",
    )
    from_dotenv = load_settings(env_file=dotenv_path)
    assert from_dotenv.database_url == "postgresql+psycopg://user:pass@db:5432/custom"
    assert from_dotenv.mlflow_tracking_uri == "http://localhost:5000"
    assert from_dotenv.horizon_days == 45

    monkeypatch.setenv("HORIZON_DAYS", "60")
    overridden = load_settings(env_file=dotenv_path)
    assert overridden.horizon_days == 60


@pytest.mark.parametrize("bad_horizon", ["0", "-10", "not-an-int"])
def test_settings_rejects_invalid_horizon(
    monkeypatch: pytest.MonkeyPatch, bad_horizon: str
) -> None:
    monkeypatch.setenv("HORIZON_DAYS", bad_horizon)
    with pytest.raises(ValidationError):
        load_settings(env_file=None)


def test_pyproject_declares_required_dependencies() -> None:
    pyproject_text = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
    for dep in EXPECTED_DEPENDENCIES:
        pattern = rf'"{re.escape(dep)}(?:\[[^\]]+\])?(?:[<>!=~]|")'
        assert re.search(pattern, pyproject_text), f"Dependency {dep!r} missing from pyproject.toml"


@pytest.mark.parametrize("module_name", EXPECTED_IMPORT_MODULES)
def test_core_stack_modules_importable(module_name: str) -> None:
    module = importlib.import_module(module_name)
    assert module is not None
