
import asyncio

from app.core.inference_limiter import InferenceConcurrencyLimiter


def test_concurrency_limit():
    async def scenario():
        limiter = InferenceConcurrencyLimiter(max_concurrent=3)

        async def simulated_inference():
            async with limiter.acquire():
                await asyncio.sleep(0.05)

        await asyncio.gather(
            *(simulated_inference() for _ in range(20))
        )

        assert limiter.active == 0
        assert limiter.peak == 3
        assert limiter.peak <= limiter.limit

    asyncio.run(scenario())