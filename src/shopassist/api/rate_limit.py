"""Sign-in attempts per username, counted in memory per API task (spec §11)."""

import math
import time
from collections import OrderedDict
from collections.abc import Callable

from shopassist.domain.errors import RateLimited

MAX_ATTEMPTS = 10
WINDOW_S = 60.0
MAX_KEYS = 4096


class LoginRateLimiter:
    """At most `MAX_ATTEMPTS` sign-ins per username per minute, in fixed windows.

    The least recently tried usernames are forgotten beyond `MAX_KEYS`, so memory stays
    bounded however many names are tried. Each API task counts on its own.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._windows: OrderedDict[str, tuple[float, int]] = OrderedDict()  # key: (start, count)

    def check(self, key: str) -> None:
        """Count an attempt. Raises `RateLimited` once the key is over the limit."""
        now = self._clock()
        start, attempts = self._windows.pop(key, (now, 0))
        if now - start >= WINDOW_S:
            start, attempts = now, 0
        self._windows[key] = (start, attempts + 1)
        if len(self._windows) > MAX_KEYS:
            self._windows.popitem(last=False)
        if attempts + 1 > MAX_ATTEMPTS:
            raise RateLimited(math.ceil(start + WINDOW_S - now))
