import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, fbeta_score, balanced_accuracy_score,
    average_precision_score, confusion_matrix
)

BASE = Path(os.environ.get(
    "RISING_WATERS_RESEARCH_DIR",
    str(Path(__file__).resolve().parent / "data")
)).expanduser()

df = pd.read_csv(
    BASE / "kerala_monthly_dataset.csv",
    parse_dates=["date"]
).sort_values("date")

df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

features = [
    "month_sin", "month_cos",
    "rain_previous_month",
    "rain_3_months", "rain_6_months"
]

target = "reported_flood_onset"

train = df[df.date.dt.year <= 2004]
val = df[df.date.dt.year.between(2005, 2014)]
test = df[df.date.dt.year.between(2015, 2022)]

assert train.date.max() < val.date.min()
assert val.date.max() < test.date.min()

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        )
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=3,
        min_samples_leaf=12,
        class_weight="balanced",
        random_state=42
    )
}

season = train.groupby("month")[target].agg(["sum", "count"])
season_rate = (season["sum"] + 1) / (season["count"] + 2)

def seasonal_scores(data):
    return data["month"].map(season_rate).to_numpy()

def metrics(y, scores, threshold):
    pred = (scores >= threshold).astype(int)

    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "f2": fbeta_score(y, pred, beta=2, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "average_precision": average_precision_score(y, scores),
        "confusion_matrix": confusion_matrix(
            y, pred, labels=[0, 1]
        ).tolist()
    }

validation_scores = {
    "Seasonal Baseline": seasonal_scores(val)
}

for name, model in models.items():
    model.fit(train[features], train[target])
    validation_scores[name] = model.predict_proba(
        val[features]
    )[:, 1]

results = []

for name, scores in validation_scores.items():
    candidates = []

    for threshold in np.unique(scores):
        result = metrics(val[target], scores, threshold)
        result["model"] = name
        result["threshold"] = float(threshold)
        candidates.append(result)

    best = max(
        candidates,
        key=lambda r: (r["f2"], r["precision"])
    )
    results.append(best)

print("\n=== VALIDATION RESULTS ===")
print(pd.DataFrame(results)[[
    "model", "precision", "recall", "f2",
    "average_precision", "threshold"
]].round(4).to_string(index=False))

selected = max(
    results,
    key=lambda r: (r["f2"], r["average_precision"])
)

name = selected["model"]

if name == "Seasonal Baseline":
    test_scores = seasonal_scores(test)
else:
    test_scores = models[name].predict_proba(
        test[features]
    )[:, 1]

final = metrics(
    test[target],
    test_scores,
    selected["threshold"]
)

majority = metrics(
    test[target],
    np.zeros(len(test)),
    0.5
)

season_selected = next(
    r for r in results
    if r["model"] == "Seasonal Baseline"
)

season_test = metrics(
    test[target],
    seasonal_scores(test),
    season_selected["threshold"]
)

print("\n=== SELECTED MODEL ===")
print(name)

print("\n=== TEMPORAL TEST RESULTS ===")
print(json.dumps(final, indent=2))

print("\n=== MAJORITY BASELINE ===")
print(json.dumps(majority, indent=2))

print("\n=== SEASONAL TEST BASELINE ===")
print(json.dumps(season_test, indent=2))

report = {
    "target": target,
    "validation_results": results,
    "selected_model": selected,
    "temporal_test": final,
    "majority_baseline": majority,
    "seasonal_baseline": season_test
}

(BASE / "monthly_model_report.json").write_text(
    json.dumps(report, indent=2, default=float)
)

print("\nMODEL EXPERIMENT COMPLETED")
print("Existing deployed model unchanged.")
