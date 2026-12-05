import os

import pytest
from pydantic import ValidationError

from shopassist.config import Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    prefixes = tuple(f"{name.upper()}__" for name in Settings.model_fields)
    exact = {name.upper() for name in Settings.model_fields}
    for key in list(os.environ):
        upper = key.upper()
        if upper in exact or upper.startswith(prefixes):
            monkeypatch.delenv(key, raising=False)


def test_offline_mode_needs_no_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM__FAKE", "true")

    settings = Settings(_env_file=None)

    assert settings.llm.fake is True
    assert settings.db.pool_max == 8


def test_missing_api_keys_fail_fast() -> None:
    with pytest.raises(ValidationError, match="OPENAI_API_KEY, ANTHROPIC_API_KEY, COHERE_API_KEY"):
        Settings(_env_file=None)


def test_nested_variables_use_double_underscore(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM__FAKE", "true")
    monkeypatch.setenv("DB__DSN", "postgresql://app:secret@db:5432/shopassist")

    settings = Settings(_env_file=None)

    assert settings.db.dsn == "postgresql://app:secret@db:5432/shopassist"


def test_prod_rejects_default_jwt_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM__FAKE", "true")
    monkeypatch.setenv("ENV", "prod")

    with pytest.raises(ValidationError, match="AUTH__JWT_SECRET"):
        Settings(_env_file=None)


def test_prod_rejects_short_jwt_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM__FAKE", "true")
    monkeypatch.setenv("ENV", "prod")
    monkeypatch.setenv("AUTH__JWT_SECRET", "too-short")

    with pytest.raises(ValidationError, match="AUTH__JWT_SECRET"):
        Settings(_env_file=None)


def test_prod_accepts_long_jwt_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM__FAKE", "true")
    monkeypatch.setenv("ENV", "prod")
    monkeypatch.setenv("AUTH__JWT_SECRET", "x" * 32)

    assert Settings(_env_file=None).env == "prod"
