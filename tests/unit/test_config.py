import os

import pytest
from pydantic import ValidationError

from shopassist.config import LLMSettings, MissingAPIKeyError, Settings
from shopassist.main import create_app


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


def test_settings_load_without_api_keys() -> None:
    # Migrations and Postgres- or Qdrant-only commands need no model keys.
    settings = Settings(_env_file=None)

    assert settings.llm.fake is False
    assert settings.openai_api_key is None


def test_require_api_keys_names_the_missing_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    settings = Settings(_env_file=None)

    settings.require_api_keys("OPENAI_API_KEY")
    with pytest.raises(MissingAPIKeyError, match="ANTHROPIC_API_KEY, COHERE_API_KEY"):
        settings.require_api_keys("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "COHERE_API_KEY")


def test_empty_api_key_counts_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "")

    with pytest.raises(MissingAPIKeyError, match="OPENAI_API_KEY"):
        Settings(_env_file=None).require_api_keys("OPENAI_API_KEY")


def test_offline_mode_requires_no_api_keys() -> None:
    Settings(_env_file=None, llm=LLMSettings(fake=True)).require_api_keys("OPENAI_API_KEY")


def test_app_startup_fails_fast_without_provider_keys() -> None:
    with pytest.raises(
        MissingAPIKeyError, match="OPENAI_API_KEY, ANTHROPIC_API_KEY, COHERE_API_KEY"
    ):
        create_app(Settings(_env_file=None))


def test_nested_variables_use_double_underscore(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM__FAKE", "true")
    monkeypatch.setenv("DB__DSN", "postgresql://app:secret@db:5432/shopassist")

    settings = Settings(_env_file=None)

    assert settings.db.dsn == "postgresql://app:secret@db:5432/shopassist"


def test_prod_rejects_default_jwt_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENV", "prod")
    monkeypatch.setenv("AUTH__ACCESS_CODE", "prod-invite-code")

    with pytest.raises(ValidationError, match="AUTH__JWT_SECRET"):
        Settings(_env_file=None)


def test_prod_rejects_short_jwt_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENV", "prod")
    monkeypatch.setenv("AUTH__JWT_SECRET", "too-short")
    monkeypatch.setenv("AUTH__ACCESS_CODE", "prod-invite-code")

    with pytest.raises(ValidationError, match="AUTH__JWT_SECRET"):
        Settings(_env_file=None)


def test_prod_rejects_default_and_empty_access_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENV", "prod")
    monkeypatch.setenv("AUTH__JWT_SECRET", "x" * 32)

    with pytest.raises(ValidationError, match="AUTH__ACCESS_CODE"):
        Settings(_env_file=None)

    monkeypatch.setenv("AUTH__ACCESS_CODE", "")
    with pytest.raises(ValidationError, match="AUTH__ACCESS_CODE"):
        Settings(_env_file=None)


def test_prod_rejects_fake_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENV", "prod")
    monkeypatch.setenv("LLM__FAKE", "true")
    monkeypatch.setenv("AUTH__JWT_SECRET", "x" * 32)
    monkeypatch.setenv("AUTH__ACCESS_CODE", "prod-invite-code")

    with pytest.raises(ValidationError, match="LLM__FAKE"):
        Settings(_env_file=None)


def test_prod_accepts_real_secrets_and_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENV", "prod")
    monkeypatch.setenv("AUTH__JWT_SECRET", "x" * 32)
    monkeypatch.setenv("AUTH__ACCESS_CODE", "prod-invite-code")

    assert Settings(_env_file=None).env == "prod"
