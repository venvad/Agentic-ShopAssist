"""Sign-in attempts per username, counted in memory per API task."""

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

    Memory is bounded by `MAX_KEYS` usernames per window. A window is never forgotten before
    it ends: forgetting the least recently tried name would let a caller reset any name's
    count by trying other names. When the table is full, new names wait for the oldest window
    to end instead. Each API task counts on its own.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        # key: (window start, attempts), oldest window first
        self._windows: OrderedDict[str, tuple[float, int]] = OrderedDict()

    def check(self, key: str) -> None:
        """Count an attempt. Raises `RateLimited` once the key is over the limit, or for a new
        key while `MAX_KEYS` others are in their windows.
        """
        now = self._clock()
        while self._windows and now - self._oldest_start() >= WINDOW_S:
            self._windows.popitem(last=False)
        if key not in self._windows and len(self._windows) >= MAX_KEYS:
            raise RateLimited(math.ceil(self._oldest_start() + WINDOW_S - now))
        start, attempts = self._windows.get(key, (now, 0))
        self._windows[key] = (start, attempts + 1)  # an existing key keeps its place
        if attempts + 1 > MAX_ATTEMPTS:
            raise RateLimited(math.ceil(start + WINDOW_S - now))

    def _oldest_start(self) -> float:
        return next(iter(self._windows.values()))[0]
