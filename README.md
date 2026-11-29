# ML Training-to-Serving System

An incremental project to practice **Applied ML, AI Backend, and ML Systems**: from model training and evaluation to API serving and performance optimization.

**Current stage: V0 — FastAPI concurrency benchmark.** The current APIs simulate I/O and CPU workloads; real model training and inference will be added later.

## Getting Started

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

API docs: http://127.0.0.1:8000/docs

## Lesson 09: FastAPI I/O Concurrency Benchmark

**Goal:** Compare how synchronous (`def`) and asynchronous (`async def`) FastAPI endpoints handle concurrent I/O waits.

**Environment:**
- FastAPI + Uvicorn (single worker), local HTTP benchmark
- `/sync-io`: `time.sleep(1)` in a `def` endpoint
- `/async-io`: `await asyncio.sleep(1)` in an `async def` endpoint
- HTTPX async client; each request simulates 1 second of I/O waiting

### Initial Results

| Requests | Sync I/O | Async I/O |
|---:|---:|---:|
| 20 | 1.05 s | 1.03 s |
| 100 | 3.18 s | 1.07 s |
| 200 | 5.30 s | 2.31 s |

All requests returned HTTP 200. Values are total elapsed time per batch, not individual request latency.

### HTTPX Connection Pool Investigation

The initial HTTPX client used its default connection limit (typically 100). After setting `max_connections=300` and `max_keepalive_connections=300`, the **200-request async** test changed:

| Configuration | Async I/O (200 requests) | Throughput |
|---|---:|---:|
| Default connection pool | 2.31 s | 86.72 req/s |
| 300 connections | **1.15 s** | **173.56 req/s** |

This supports a client-side connection-pool bottleneck in the initial run. Other concurrency levels were not rerun with the new configuration.

### Findings

1. Sync endpoints can serve concurrent requests through FastAPI's thread pool, but thread capacity limits concurrent blocking operations.
2. Async endpoints can overlap non-blocking waits without reserving a thread per request.
3. Benchmark clients can become bottlenecks: HTTPX connection limits affected the 200-request result.
4. `async def` does not automatically make blocking code non-blocking.

**Limitations:** These are single-run, local tests with simulated waits. Batch throughput (`requests / elapsed time`) is not sustained server capacity. A rigorous comparison requires identical client settings and repeated runs.

### Run the Benchmark

```bash
python benchmarks/benchmark.py /sync-io 100
python benchmarks/benchmark.py /async-io 100
python benchmarks/benchmark.py /async-io 200
```

## Roadmap

- **V0 (current):** FastAPI endpoints and concurrency benchmarks.
- **V1:** Concurrency control, API testing, and CI/CD.
- **V2:** Reproducible ML training and evaluation pipeline.
- **V3:** Real model inference API, deployment, and performance measurement.
- **Optional:** GPU profiling, batching, and further serving optimizations.

**Next:** Lesson 10 — Race Conditions, Lock, and Semaphore, applied to inference concurrency control.
