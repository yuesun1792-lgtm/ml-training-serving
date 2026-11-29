import httpx
from sklearn.datasets import load_breast_cancer

dataset = load_breast_cancer()
features = dataset.data[0].tolist()

response = httpx.post(
    "http://127.0.0.1:8000/predict",
    json={"features": features},
)

print(response.status_code)
print(response.json())