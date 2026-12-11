"""Application settings: the only module that reads environment variables."""

from typing import Literal, Self

from pydantic import BaseModel, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_JWT_SECRET = "change-me-local-only"  # noqa: S105 - local-only default, rejected in prod
DEFAULT_ACCESS_CODE = "local-access"  # local-only default, rejected in prod
MIN_PROD_JWT_SECRET_BYTES = 32


APIKeyName = Literal["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "COHERE_API_KEY"]


class MissingAPIKeyError(Exception):
    """A command that calls a model provider was started without that provider's key."""


class DBSettings(BaseModel):
    dsn: str = "postgresql://app:app@localhost:5432/shopassist"
    migrator_dsn: str = "postgresql://migrator:migrator@localhost:5432/shopassist"
    pool_min: int = 1
    pool_max: int = 8


class QdrantSettings(BaseModel):
    url: str = "http://localhost:6333"
    api_key: SecretStr = SecretStr("")
    products_alias: str = "products"
    reviews_alias: str = "reviews"


class LLMSettings(BaseModel):
    router_config: str = "src/shopassist/llm/router.yaml"
    fake: bool = False


class RetrievalSettings(BaseModel):
    candidates: int = 20
    rerank_timeout_ms: int = 1000  # ~2x measured Cohere p99 (docs/decisions.md, Search & Ingestion)


class AuthSettings(BaseModel):
    jwt_secret: SecretStr = SecretStr(DEFAULT_JWT_SECRET)
    issuer: str = "shopassist"
    audience: str = "shopassist-api"
    token_ttl_min: int = 720
    access_code: SecretStr = SecretStr(DEFAULT_ACCESS_CODE)


class UISettings(BaseModel):
    api_base_url: str = "http://localhost:8000"


class CORSSettings(BaseModel):
    allowed_origins: list[str] = ["http://localhost:8501"]


class LimitsSettings(BaseModel):
    turns_per_minute: int = 20
    turns_per_day: int = 300
    max_message_chars: int = 4000


class AgentSettings(BaseModel):
    turn_timeout_s: int = 60
    turn_token_budget: int = 40_000
    history_tokens: int = 8000


class IngestSettings(BaseModel):
    max_reviews_per_product: int = 200


class EvalsSettings(BaseModel):
    judge_model: str = "anthropic/claude-opus-5-5"
    seed_model: str = "openai/gpt-6-sol"


class LogSettings(BaseModel):
    level: str = "INFO"


class DataSettings(BaseModel):
    products_path: str = "data/products.jsonl"
    reviews_path: str = "data/reviews.jsonl"


class Settings(BaseSettings):
    """All configuration, validated once at startup.

    Nested groups map to `GROUP__FIELD` environment variables (for example `DB__DSN`).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",
        extra="ignore",
    )

    env: Literal["local", "prod"] = "local"
    app_version: str = "dev"

    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    cohere_api_key: SecretStr | None = None

    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "shopassist"
    langsmith_tracing: bool = False

    db: DBSettings = DBSettings()
    qdrant: QdrantSettings = QdrantSettings()
    llm: LLMSettings = LLMSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    auth: AuthSettings = AuthSettings()
    ui: UISettings = UISettings()
    cors: CORSSettings = CORSSettings()
    limits: LimitsSettings = LimitsSettings()
    agent: AgentSettings = AgentSettings()
    ingest: IngestSettings = IngestSettings()
    evals: EvalsSettings = EvalsSettings()
    log: LogSettings = LogSettings()
    data: DataSettings = DataSettings()

    def require_api_keys(self, *names: APIKeyName) -> None:
        """Raise `MissingAPIKeyError` unless every named key (for example `OPENAI_API_KEY`) is set.

        Called by the code that uses the providers, so migrations and Postgres- or Qdrant-only
        commands run without model keys. Nothing is required when `LLM__FAKE=true`.
        """
        if self.llm.fake:
            return
        keys = {
            "OPENAI_API_KEY": self.openai_api_key,
            "ANTHROPIC_API_KEY": self.anthropic_api_key,
            "COHERE_API_KEY": self.cohere_api_key,
        }
        missing = [name for name in names if not (key := keys[name]) or not key.get_secret_value()]
        if missing:
            msg = f"missing API keys (set them or LLM__FAKE=true): {', '.join(missing)}"
            raise MissingAPIKeyError(msg)

    @model_validator(mode="after")
    def _check_prod_secrets(self) -> Self:
        if self.env == "prod":
            if self.llm.fake:
                msg = "LLM__FAKE must be false in prod"
                raise ValueError(msg)
            secret = self.auth.jwt_secret.get_secret_value()
            if secret == DEFAULT_JWT_SECRET or len(secret.encode()) < MIN_PROD_JWT_SECRET_BYTES:
                msg = (
                    "AUTH__JWT_SECRET must be set to a value of at least "
                    f"{MIN_PROD_JWT_SECRET_BYTES} bytes in prod"
                )
                raise ValueError(msg)
            code = self.auth.access_code.get_secret_value()
            if not code or code == DEFAULT_ACCESS_CODE:
                msg = "AUTH__ACCESS_CODE must be set to a non-default value in prod"
                raise ValueError(msg)
        return self
