
import asyncio
import statistics
import time
import sys

import httpx
from sklearn.datasets import load_breast_cancer


URL = "http://127.0.0.1:8000/predict"


async def run_benchmark(total_requests, concurrency):
    features = load_breast_cancer().data[0].tolist()
    payload = {"features": features}

    semaphore = asyncio.Semaphore(concurrency)
    latencies = []
    errors = 0

    async with httpx.AsyncClient(timeout=30.0) as client:

        async def send_request():
            nonlocal errors

            async with semaphore:
                start = time.perf_counter()

                try:
                    response = await client.post(
                        URL,
                        json=payload,
                    )

                    response.raise_for_status()

                    latencies.append(
                        time.perf_counter() - start
                    )

                except httpx.HTTPError:
                    errors += 1

        start = time.perf_counter()

        await asyncio.gather(
            *(send_request() for _ in range(total_requests))
        )

        elapsed = time.perf_counter() - start

    latencies.sort()
    success = len(latencies)

    def percentile(p):
        if not latencies:
            return None
        index = (len(latencies) - 1) * p
        lower = int(index)
        upper = min(lower + 1, len(latencies) - 1)
        weight = index - lower
        return (
            latencies[lower] * (1 - weight)
            + latencies[upper] * weight
        )

    print(f"Total Requests: {total_requests}")
    print(f"Concurrency:    {concurrency}")
    print(f"Success:        {success}")
    print(f"Errors:         {errors}")
    print(f"Elapsed:        {elapsed:.3f}s")
    print(f"Throughput:     {success / elapsed:.2f} req/s")

    if latencies:
        print(f"P50 Latency:    {percentile(0.50)*1000:.2f} ms")
        print(f"P95 Latency:    {percentile(0.95)*1000:.2f} ms")
        print(f"P99 Latency:    {percentile(0.99)*1000:.2f} ms")


if __name__ == "__main__":
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    concurrency = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    asyncio.run(run_benchmark(total, concurrency))
