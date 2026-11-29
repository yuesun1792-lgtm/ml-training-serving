
from pathlib import Path

import joblib
import numpy as np


MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "artifacts"
    / "model_v1.joblib"
)


class ModelService:
    def __init__(self, model_path=MODEL_PATH):
        artifact = joblib.load(model_path)

        self.model = artifact["model"]
        self.feature_names = artifact["feature_names"]
        self.target_names = artifact["target_names"]
        self.version = artifact["version"]

    
    def predict(self, features: list[float]):
        X = np.asarray([features], dtype=np.float64)

        probabilities = self.model.predict_proba(X)[0]

        predicted_index = int(np.argmax(probabilities))
        predicted_class = int(self.model.classes_[predicted_index])

        return {
            "prediction": self.target_names[predicted_class],
            "probability": float(probabilities[predicted_index]),
            "model_version": self.version,
        }

