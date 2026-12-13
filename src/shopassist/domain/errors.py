"""Business errors. `code` is the stable name the API and the agents' tools report them by."""

from typing import ClassVar


class DomainError(Exception):
    code: ClassVar[str] = "internal"


class NotFound(DomainError):  # noqa: N818 - domain errors omit the Error suffix by convention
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


class NotInCart(DomainError):  # noqa: N818
    code = "not_in_cart"

    def __init__(self, asin: str, requested: int, in_cart: int) -> None:
        super().__init__(f"{asin}: requested {requested}, in cart {in_cart}")
        self.asin = asin
        self.requested = requested
        self.in_cart = in_cart


class LLMUnavailableError(DomainError):
    """Every model deployment failed, fallbacks included."""

    code = "llm_unavailable"


class ApprovalStale(DomainError):  # noqa: N818
    """The approval answers an interrupt the thread is no longer waiting on."""

    code = "approval_stale"


class ThreadBusy(DomainError):  # noqa: N818
    """Another run holds the thread's lease."""

    code = "thread_busy"


class RateLimited(DomainError):  # noqa: N818
    code = "rate_limited"

    def __init__(self, retry_after_s: int) -> None:
        super().__init__(f"too many requests; retry in {retry_after_s} s")
        self.retry_after_s = retry_after_s
