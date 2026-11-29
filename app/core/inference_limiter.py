
import asyncio
from contextlib import asynccontextmanager


class InferenceConcurrencyLimiter:
    def __init__(self, max_concurrent: int = 3):
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")

        self.limit = max_concurrent
        self.semaphore = asyncio.Semaphore(max_concurrent)

        self.active = 0
        self.peak = 0

    @asynccontextmanager
    async def acquire(self):
        async with self.semaphore:
            self.active += 1
            self.peak = max(self.peak, self.active)

            try:
                yield
            finally:
                self.active -= 1

    def stats(self):
        return {
            "active": self.active,
            "peak": self.peak,
            "limit": self.limit,
        }
