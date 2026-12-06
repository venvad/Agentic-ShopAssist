from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest

from shopassist.config import LimitsSettings
from shopassist.domain.errors import NotFound, RateLimited, ThreadBusy
from shopassist.domain.models import RateWindow, Thread
from shopassist.domain.ports import RateUnit
from shopassist.services.thread_service import ThreadService


class FakeThreadStore:
    def __init__(self) -> None:
        self.threads: dict[UUID, Thread] = {}
        self.leases: dict[UUID, UUID] = {}

    async def create(self, thread_id: UUID, user_id: str) -> Thread:
        thread = Thread(id=thread_id, user_id=user_id, last_active_at=datetime.now(UTC))
        self.threads[thread_id] = thread
        return thread

    async def get(self, thread_id: UUID) -> Thread | None:
        return self.threads.get(thread_id)

    async def acquire_lease(
        self, thread_id: UUID, user_id: str, owner: UUID, ttl: timedelta
    ) -> bool:
        thread = self.threads.get(thread_id)
        if thread is None or thread.user_id != user_id or thread_id in self.leases:
            return False
        self.leases[thread_id] = owner
        return True

    async def renew_lease(self, thread_id: UUID, owner: UUID, ttl: timedelta) -> bool:
        return self.leases.get(thread_id) == owner

    async def release_lease(self, thread_id: UUID, owner: UUID) -> None:
        if self.leases.get(thread_id) == owner:
            del self.leases[thread_id]


class FakeRateLimitStore:
    def __init__(self) -> None:
        self.counts: dict[str, int] = {}

    async def hit(self, bucket_key: str, unit: RateUnit) -> RateWindow:
        count = self.counts.get(bucket_key, 0) + 1
        self.counts[bucket_key] = count
        return RateWindow(count=count, retry_after_s=30 if unit == "minute" else 3600)


def _service(limits: LimitsSettings | None = None) -> ThreadService:
    return ThreadService(FakeThreadStore(), FakeRateLimitStore(), limits or LimitsSettings())


async def test_foreign_or_unknown_threads_raise_not_found() -> None:
    service = _service()
    thread = await service.create("user:alice")

    assert await service.get("user:alice", thread.id) == thread
    with pytest.raises(NotFound):
        await service.get("user:bob", thread.id)
    with pytest.raises(NotFound):
        await service.get("user:alice", uuid4())


async def test_per_minute_and_per_day_limits_are_both_enforced() -> None:
    per_minute = _service(LimitsSettings(turns_per_minute=1, turns_per_day=10))
    await per_minute.count_turn("user:alice")
    with pytest.raises(RateLimited) as exc_min:
        await per_minute.count_turn("user:alice")
    assert exc_min.value.retry_after_s == 30

    per_day = _service(LimitsSettings(turns_per_minute=10, turns_per_day=2))
    await per_day.count_turn("user:alice")
    await per_day.count_turn("user:alice")
    with pytest.raises(RateLimited) as exc_day:
        await per_day.count_turn("user:alice")
    assert exc_day.value.retry_after_s == 3600


async def test_lease_lifecycle_blocks_concurrent_run_until_released() -> None:
    service = _service()
    thread = await service.create("user:alice")

    lease_id = await service.acquire_lease(thread)
    with pytest.raises(ThreadBusy):
        await service.acquire_lease(thread)
    assert await service.renew_lease(thread.id, lease_id) is True

    await service.release_lease(thread.id, lease_id)
    assert await service.renew_lease(thread.id, lease_id) is False
    assert await service.acquire_lease(thread) != lease_id
