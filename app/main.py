
import asyncio
import time
import os

from fastapi import FastAPI, Query
from app.core.inference_limiter import InferenceConcurrencyLimiter
from app.core.model_service import ModelService
from contextlib import asynccontextmanager

import math

from fastapi import Request
from pydantic import BaseModel, Field, field_validator

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model_service = ModelService()
    yield

# lifespan: 模型只在每次服务进程启动时加载一次，而不是每次收到预测请求都重新读取文件。
app = FastAPI(
    title="ML Training-to-Serving",
    lifespan=lifespan,
)

class PredictRequest(BaseModel):
    features: list[float] = Field(min_length=30, max_length=30)

    @field_validator("features")
    @classmethod
    def validate_features(cls, values):
        if not all(math.isfinite(v) for v in values):
            raise ValueError("All features must be finite")
        return values


@app.post("/predict")
def predict(payload: PredictRequest, request: Request):
    # 在当前 FastAPI Application 上保存了一个共享的服务对象
    service = request.app.state.model_service
    return service.predict(payload.features)

limiter = InferenceConcurrencyLimiter(max_concurrent=3)

@app.get("/predict-simulated")
async def predict_simulated():
    async with limiter.acquire():
        await asyncio.sleep(1)

        return {"status": "completed"}

@app.get("/inference-stats")
async def inference_stats():
    return limiter.stats()


@app.get("/sync-io")
def sync_io():
    time.sleep(1)

    return {
        "mode": "sync",
        "pid": os.getpid(),
    }


@app.get("/async-io")
async def async_io():
    await asyncio.sleep(1)

    return {
        "mode": "async",
        "pid": os.getpid(),
    }


@app.get("/cpu")
async def cpu_work(
    n: int = Query(default=1_000_000, ge=1, le=10_000_000)
):
    total = sum(i * i for i in range(n))

    return {
        "result": total,
        "pid": os.getpid(),
    }

@app.get("/cpu-sync")
def cpu_sync(
    n: int = Query(default=1_000_000, ge=1, le=10_000_000)
):
    total = sum(i * i for i in range(n))
    return {
        "result": total,
        "pid": os.getpid(),
    }

@app.get("/health")
async def health():
    return {"status": "ok"}