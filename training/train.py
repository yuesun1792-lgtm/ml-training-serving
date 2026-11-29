
from pathlib import Path

import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)


def train():
    dataset = load_breast_cancer()

    X = dataset.data
    y = dataset.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("Accuracy:", accuracy_score(y_test, predictions))
    print("ROC-AUC:", roc_auc_score(y_test, probabilities))

    artifact = {
        "model": model,
        "feature_names": list(dataset.feature_names),
        "target_names": list(dataset.target_names),
        "version": "v1",
    }

    joblib.dump(artifact, ARTIFACT_DIR / "model_v1.joblib")

    print("Saved model to artifacts/model_v1.joblib")


if __name__ == "__main__":
    train()
