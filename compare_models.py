import json
from pathlib import Path

import pandas as pd
import sklearn

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.metrics import (
    make_scorer, precision_score, recall_score, f1_score
)

BASE = Path(__file__).resolve().parent

df = pd.read_excel(BASE / "Dataset/flood dataset.xlsx")

features = [
    "Temp", "Humidity", "Cloud Cover", "ANNUAL",
    "Jan-Feb", "Mar-May", "Jun-Sep",
    "Oct-Dec", "avgjune", "sub"
]

X = df[features].to_numpy()
y = df["flood"].to_numpy()

models = {
    "Majority Baseline": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Class-weighted Random Forest": RandomForestClassifier(
        class_weight="balanced", random_state=42
    ),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

cv = RepeatedStratifiedKFold(
    n_splits=5, n_repeats=5, random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "balanced_accuracy": "balanced_accuracy",
    "average_precision": "average_precision"
}

results = []

for name, model in models.items():
    pipeline = make_pipeline(StandardScaler(), model)

    scores = cross_validate(
        pipeline, X, y, cv=cv,
        scoring=scoring, error_score="raise"
    )

    result = {"model": name}

    for metric in scoring:
        values = scores["test_" + metric]
        result[metric] = float(values.mean())
        result[metric + "_std"] = float(values.std())

    results.append(result)

report = {
    "dataset_size": len(df),
    "no_flood": int((y == 0).sum()),
    "flood": int((y == 1).sum()),
    "folds": 5,
    "repeats": 5,
    "random_state": 42,
    "sklearn_version": sklearn.__version__,
    "results": results
}

(BASE / "Model/comparison.json").write_text(
    json.dumps(report, indent=2) + "\n"
)

table = pd.DataFrame(results)

columns = [
    "model", "accuracy", "precision",
    "recall", "f1", "balanced_accuracy",
    "average_precision"
]

print(table[columns].round(4).to_string(index=False))
print("\nMODEL COMPARISON COMPLETED")
print("Existing deployed model unchanged.")
