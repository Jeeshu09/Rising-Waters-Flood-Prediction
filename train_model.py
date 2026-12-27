from pathlib import Path
import json
import pickle
import pandas as pd
import sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_validate
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

BASE = Path(__file__).resolve().parent

df = pd.read_excel(BASE / "Dataset/flood dataset.xlsx")
features = [
    "Temp", "Humidity", "Cloud Cover", "ANNUAL",
    "Jan-Feb", "Mar-May", "Jun-Sep", "Oct-Dec",
    "avgjune", "sub"
]

X = df[features].to_numpy()
y = df["flood"].to_numpy()

pipeline = make_pipeline(
    StandardScaler(),
    RandomForestClassifier(random_state=42)
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipeline.fit(X_train, y_train)
pred = pipeline.predict(X_test)

metrics = {
    "dataset_size": len(df),
    "test_size": len(y_test),
    "accuracy": accuracy_score(y_test, pred),
    "precision": precision_score(y_test, pred, zero_division=0),
    "recall": recall_score(y_test, pred, zero_division=0),
    "f1_score": f1_score(y_test, pred, zero_division=0),
    "confusion_matrix": confusion_matrix(
        y_test, pred, labels=[0, 1]
    ).tolist(),
    "sklearn_version": sklearn.__version__,
    "features": features
}

cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

scores = cross_validate(
    pipeline, X, y, cv=cv,
    scoring=["accuracy", "precision", "recall", "f1"]
)

metrics["cross_validation"] = {
    name: float(scores["test_" + name].mean())
    for name in ["accuracy", "precision", "recall", "f1"]
}

pipeline.fit(X, y)

with open(BASE / "Model/transform.save", "wb") as f:
    pickle.dump(pipeline.named_steps["standardscaler"], f)

with open(BASE / "Model/floods.save", "wb") as f:
    pickle.dump(pipeline.named_steps["randomforestclassifier"], f)

(BASE / "Model/metrics.json").write_text(
    json.dumps(metrics, indent=2)
)

print(json.dumps(metrics, indent=2))
print("\nMODEL TRAINING COMPLETED")
