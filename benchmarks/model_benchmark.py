
import statistics
import time

from sklearn.datasets import load_breast_cancer

from app.core.model_service import ModelService


def benchmark_model(iterations=2000):
    service = ModelService()

    features = load_breast_cancer().data[0].tolist()

    # Warmup：避免第一次执行的初始化影响结果
    for _ in range(100):
        service.predict(features)

    latencies = []

    for _ in range(iterations):
        start = time.perf_counter()

        service.predict(features)

        elapsed = time.perf_counter() - start
        latencies.append(elapsed * 1000)

    latencies.sort()

    def percentile(p):
        index = int((len(latencies) - 1) * p)
        return latencies[index]

    print(f"Iterations: {iterations}")
    print(f"Average: {statistics.mean(latencies):.3f} ms")
    print(f"P50: {percentile(0.50):.3f} ms")
    print(f"P95: {percentile(0.95):.3f} ms")
    print(f"P99: {percentile(0.99):.3f} ms")


if __name__ == "__main__":
    benchmark_model()
