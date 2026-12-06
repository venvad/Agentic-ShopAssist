"""Threads: ownership, per-user turn limits and the one-run-per-thread lease (spec §11)."""

from datetime import timedelta
from uuid import UUID, uuid4

from shopassist.config import LimitsSettings
from shopassist.domain.errors import NotFound, RateLimited, ThreadBusy
from shopassist.domain.models import Thread
from shopassist.domain.ports import RateLimitStore, RateUnit, ThreadStore

# Longer than a turn may run (60 s), and renewed with every heartbeat while it streams.
LEASE_TTL = timedelta(seconds=90)


class ThreadService:
    def __init__(
        self, threads: ThreadStore, rate_limits: RateLimitStore, limits: LimitsSettings
    ) -> None:
        self._threads = threads
        self._rate_limits = rate_limits
        self._limits = limits

    async def create(self, user_id: str) -> Thread:
        return await self._threads.create(uuid4(), user_id)

    async def get(self, user_id: str, thread_id: UUID) -> Thread:
        """The caller's thread. Someone else's thread is reported as missing, never as theirs."""
        thread = await self._threads.get(thread_id)
        if thread is None or thread.user_id != user_id:
            msg = f"thread {thread_id} not found"
            raise NotFound(msg)
        return thread

    async def count_turn(self, user_id: str) -> None:
        """Count a message or an approval against the user's per-minute and per-day limits.

        Raises:
            RateLimited: a limit is exceeded; `retry_after_s` says when its window resets.
        """
        limits: tuple[tuple[RateUnit, int], ...] = (
            ("minute", self._limits.turns_per_minute),
            ("day", self._limits.turns_per_day),
        )
        for unit, limit in limits:
            window = await self._rate_limits.hit(f"{user_id}:{unit}", unit)
            if window.count > limit:
                raise RateLimited(window.retry_after_s)

    async def acquire_lease(self, thread: Thread) -> UUID:
        """Start a run on the thread and return its lease ID. Raises `ThreadBusy` if one runs."""
        lease_id = uuid4()
        if not await self._threads.acquire_lease(thread.id, thread.user_id, lease_id, LEASE_TTL):
            msg = "this conversation is already answering a message"
            raise ThreadBusy(msg)
        return lease_id

    async def renew_lease(self, thread_id: UUID, lease_id: UUID) -> bool:
        return await self._threads.renew_lease(thread_id, lease_id, LEASE_TTL)

    async def release_lease(self, thread_id: UUID, lease_id: UUID) -> None:
        await self._threads.release_lease(thread_id, lease_id)
