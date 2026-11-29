
import asyncio
import time
import sys

import httpx
from collections import Counter


async def benchmark(endpoint, concurrency=20):
    url = f"http://127.0.0.1:8000{endpoint}"

    # async with httpx.AsyncClient(timeout=60) as client:
    async with httpx.AsyncClient(
    timeout=60,
    limits=httpx.Limits(
        max_connections=300,
        max_keepalive_connections=300,
    ),
) as client:
        start = time.perf_counter()

        responses = await asyncio.gather(
            *[
                client.get(url)
                for _ in range(concurrency)
            ],
            return_exceptions=True,
        )

        elapsed = time.perf_counter() - start

        success = sum(
            isinstance(r, httpx.Response)
            and r.status_code == 200
            for r in responses
        )
        
        status_counts = Counter(
        r.status_code
        for r in responses
        if isinstance(r, httpx.Response)
    )

    errors = Counter(
        type(r).__name__
        for r in responses
        if isinstance(r, Exception)
    )

    print("HTTP status:", dict(status_counts))
    print("Exceptions:", dict(errors))

    print(f"Endpoint: {endpoint}")
    print(f"Requests: {concurrency}")
    print(f"Success: {success}")
    print(f"Elapsed: {elapsed:.2f}s")
    print(f"Throughput: {success / elapsed:.2f} req/s")


if __name__ == "__main__":
    # endpoint = sys.argv[1] if len(sys.argv) > 1 else "/async-io"
    # asyncio.run(benchmark(endpoint))
    endpoint = sys.argv[1]
    concurrency = int(sys.argv[2])
    asyncio.run(benchmark(endpoint, concurrency))
