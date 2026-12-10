import pytest

from shopassist.api.rate_limit import MAX_ATTEMPTS, MAX_KEYS, WINDOW_S, LoginRateLimiter
from shopassist.domain.errors import RateLimited


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_the_eleventh_attempt_in_a_minute_is_limited() -> None:
    clock = Clock()
    limiter = LoginRateLimiter(clock)
    for _ in range(MAX_ATTEMPTS):
        limiter.check("alice")
    clock.now += 20

    with pytest.raises(RateLimited) as caught:
        limiter.check("alice")

    assert caught.value.retry_after_s == 40


def test_each_username_has_its_own_window() -> None:
    limiter = LoginRateLimiter(Clock())
    for _ in range(MAX_ATTEMPTS):
        limiter.check("alice")

    limiter.check("bob")


def test_a_new_window_starts_counting_again() -> None:
    clock = Clock()
    limiter = LoginRateLimiter(clock)
    for _ in range(MAX_ATTEMPTS):
        limiter.check("alice")
    clock.now += WINDOW_S

    limiter.check("alice")


def test_trying_other_names_never_resets_a_names_count() -> None:
    clock = Clock()
    limiter = LoginRateLimiter(clock)
    for _ in range(MAX_ATTEMPTS):
        limiter.check("alice")
    clock.now += 20
    for i in range(MAX_KEYS - 1):
        limiter.check(f"user{i}")

    with pytest.raises(RateLimited) as full:
        limiter.check("one-name-too-many")
    with pytest.raises(RateLimited):
        limiter.check("alice")

    assert full.value.retry_after_s == 40  # when alice's window, the oldest, ends


def test_a_full_table_takes_new_names_once_windows_end() -> None:
    clock = Clock()
    limiter = LoginRateLimiter(clock)
    for i in range(MAX_KEYS):
        limiter.check(f"user{i}")
    clock.now += WINDOW_S

    limiter.check("alice")
