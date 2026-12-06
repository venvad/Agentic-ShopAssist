"""Business errors. `code` is the stable name the API and the agents' tools report them by."""

from typing import ClassVar


class DomainError(Exception):
    code: ClassVar[str] = "internal"


class NotFound(DomainError):  # noqa: N818 - names from the spec's error hierarchy (§15)
    code = "not_found"


class Conflict(DomainError):  # noqa: N818
    code = "conflict"


class NotPurchasable(DomainError):  # noqa: N818
    code = "not_purchasable"


class InsufficientStock(DomainError):  # noqa: N818
    code = "insufficient_stock"

    def __init__(self, asin: str, requested: int, available: int) -> None:
        super().__init__(f"{asin}: requested {requested}, available {available}")
        self.asin = asin
        self.requested = requested
        self.available = available


class LLMUnavailableError(DomainError):
    """Every model deployment failed, fallbacks included."""

    code = "llm_unavailable"
