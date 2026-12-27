import json
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    RepeatedStratifiedKFold, cross_validate
)

BASE = Path(__file__).resolve().parent
path = next((BASE / "Dataset").rglob("*.xlsx"))

df = pd.read_excel(path)
X = df.drop(columns=["flood"])
y = df["flood"]

cv = RepeatedStratifiedKFold(
    n_splits=5, n_repeats=5, random_state=42
)

rf = RandomForestClassifier(
    random_state=42, n_jobs=-1
)

experiments = [
    (
        "Rainfall-only decision stump",
        X[["Jun-Sep"]],
        DecisionTreeClassifier(
            max_depth=1, random_state=42
        )
    ),
    ("Random Forest - all features", X, rf),
    (
        "Without Jun-Sep",
        X.drop(columns=["Jun-Sep"]),
        rf
    ),
    (
        "Without Jun-Sep and ANNUAL",
        X.drop(columns=["Jun-Sep", "ANNUAL"]),
        rf
    ),
    (
        "Temperature, Humidity, Cloud Cover only",
        X[["Temp", "Humidity", "Cloud Cover"]],
        rf
    )
]

results = []

for name, features, model in experiments:
    scores = cross_validate(
        model, features, y, cv=cv,
        scoring=[
            "accuracy", "recall", "f1",
            "balanced_accuracy"
        ],
        error_score="raise"
    )

    row = {"experiment": name}

    for metric in [
        "accuracy", "recall", "f1",
        "balanced_accuracy"
    ]:
        values = scores["test_" + metric]
        row[metric] = float(values.mean())
        row[metric + "_std"] = float(values.std())

    results.append(row)

ranges = {
    str(label): {
        "min": float(group["Jun-Sep"].min()),
        "max": float(group["Jun-Sep"].max())
    }
    for label, group in df.groupby("flood")
}

report = {
    "dataset": str(path.relative_to(BASE)),
    "records": len(df),
    "features": len(X.columns),
    "missing_values": int(df.isna().sum().sum()),
    "duplicate_rows": int(df.duplicated().sum()),
    "duplicate_inputs": int(X.duplicated().sum()),
    "class_distribution": {
        str(k): int(v)
        for k, v in y.value_counts().items()
    },
    "jun_sep_ranges": ranges,
    "folds": 5,
    "repeats": 5,
    "random_state": 42,
    "sklearn_version": sklearn.__version__,
    "results": results,
    "limitations": [
        "Small and imbalanced historical dataset.",
        "Dataset provenance and label generation unverified.",
        "Rainfall features show strong target separation.",
        "Potential target leakage is not ruled out.",
        "No independent temporal or geographic validation.",
        "Not suitable for operational flood forecasting."
    ]
}

output = BASE / "Model/dataset_audit.json"
output.write_text(
    json.dumps(report, indent=2) + "\n"
)

print(pd.DataFrame(results)[[
    "experiment", "accuracy", "recall",
    "f1", "balanced_accuracy"
]].round(4).to_string(index=False))

print("\nDATASET AUDIT REPORT GENERATED")
print("Saved:", output)
print("Existing prediction model unchanged.")
