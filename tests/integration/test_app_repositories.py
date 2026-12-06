"""Threads, users and rate limits in Postgres, as the `app` role (spec §6.2, §11)."""

from datetime import timedelta
from uuid import uuid4

import psycopg

from shopassist.infra.db import Pool
from shopassist.infra.repositories.rate_limits import RateLimitRepository
from shopassist.infra.repositories.threads import ThreadRepository
from shopassist.infra.repositories.users import UserRepository
from tests.conftest import DSNs

LEASE = timedelta(seconds=90)


async def test_a_thread_is_created_and_read_back(pool: Pool) -> None:
    threads = ThreadRepository(pool)

    created = await threads.create(uuid4(), "user:alice")

    assert await threads.get(created.id) == created
    assert await threads.get(uuid4()) is None


async def test_only_one_run_holds_the_lease(pool: Pool) -> None:
    threads = ThreadRepository(pool)
    thread = await threads.create(uuid4(), "user:alice")
    run_a, run_b = uuid4(), uuid4()

    assert await threads.acquire_lease(thread.id, "user:alice", run_a, LEASE)
    assert not await threads.acquire_lease(thread.id, "user:alice", run_b, LEASE)

    await threads.release_lease(thread.id, run_a)
    assert await threads.acquire_lease(thread.id, "user:alice", run_b, LEASE)


async def test_the_lease_needs_the_owning_user(pool: Pool) -> None:
    threads = ThreadRepository(pool)
    thread = await threads.create(uuid4(), "user:alice")

    assert not await threads.acquire_lease(thread.id, "user:mallory", uuid4(), LEASE)


async def test_an_expired_run_cannot_clear_or_renew_the_lease_taken_over_from_it(
    pool: Pool,
) -> None:
    threads = ThreadRepository(pool)
    thread = await threads.create(uuid4(), "user:alice")
    run_a, run_b = uuid4(), uuid4()
    await threads.acquire_lease(thread.id, "user:alice", run_a, timedelta(seconds=-1))

    assert await threads.acquire_lease(thread.id, "user:alice", run_b, LEASE)  # A expired
    await threads.release_lease(thread.id, run_a)  # A's late `finally`
    renewed_by_a = await threads.renew_lease(thread.id, run_a, LEASE)

    assert not renewed_by_a
    assert not await threads.acquire_lease(thread.id, "user:alice", uuid4(), LEASE)  # B holds it
    assert await threads.renew_lease(thread.id, run_b, LEASE)


async def test_a_username_is_registered_once(pool: Pool) -> None:
    users = UserRepository(pool)

    assert await users.get_password_hash("alice") is None
    assert await users.create("alice", "hash-1")
    assert not await users.create("alice", "hash-2")
    assert await users.get_password_hash("alice") == "hash-1"


async def test_rate_limit_counts_within_a_window(pool: Pool) -> None:
    limits = RateLimitRepository(pool)

    counts = [(await limits.hit("user:alice:minute", "minute")).count for _ in range(3)]
    other = await limits.hit("user:bob:minute", "minute")

    assert counts == [1, 2, 3]
    assert other.count == 1
    assert 0 < other.retry_after_s <= 60


async def test_rate_limit_restarts_in_a_new_window(pool: Pool, postgres_dsns: DSNs) -> None:
    limits = RateLimitRepository(pool)
    await limits.hit("user:alice:day", "day")
    await limits.hit("user:alice:day", "day")
    with psycopg.connect(postgres_dsns.migrator, autocommit=True) as conn:
        conn.execute(
            "UPDATE app.rate_limits SET window_start = window_start - interval '1 day' "
            "WHERE bucket_key = 'user:alice:day'"
        )

    window = await limits.hit("user:alice:day", "day")

    assert window.count == 1
