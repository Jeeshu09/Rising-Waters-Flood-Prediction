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
    f1_score, balanced_accuracy_score,
    average_precision_score, roc_auc_score,
    confusion_matrix
)

BASE = Path(os.environ.get(
    "RISING_WATERS_RESEARCH_DIR",
    str(Path(__file__).resolve().parent / "data")
)).expanduser()

events = pd.read_csv(BASE / "floodevents_indofloods.csv")
rain = pd.read_csv(BASE / "precipitation_variables_indofloods.csv")

df = events.merge(
    rain, on="EventID", validate="one_to_one"
)

df["date"] = pd.to_datetime(df["Start Date"])
df["end"] = pd.to_datetime(df["End Date"])

df["gauge"] = df["EventID"].str.rsplit("-", n=1).str[0]

assert set(df["Flood Type"]) == {"Flood", "Severe Flood"}

df["target"] = (
    df["Flood Type"] == "Severe Flood"
).astype(int)

df["month_sin"] = np.sin(2*np.pi*df.date.dt.month/12)
df["month_cos"] = np.cos(2*np.pi*df.date.dt.month/12)

rain_features = [f"T{i}d" for i in range(1, 11)]

df[rain_features] = df[rain_features].apply(
    pd.to_numeric, errors="coerce"
)

values = df[rain_features].to_numpy()

valid = (
    np.isfinite(values).all(axis=1)
    & (values >= 0).all(axis=1)
    & (np.diff(values, axis=1) >= -0.01).all(axis=1)
)

print("Invalid rainfall records:", int((~valid).sum()))

df = df.loc[valid].dropna(subset=["date", "end"]).copy()

features = [
    "T1d", "T3d", "T5d", "T7d", "T10d",
    "month_sin", "month_cos"
]

gauges = sorted(df["gauge"].unique())
rng = np.random.default_rng(42)

held_out = set(rng.choice(
    gauges,
    size=max(1, int(len(gauges)*0.2)),
    replace=False
))

unseen = df["gauge"].isin(held_out)

train = df[
    (df["end"].dt.year <= 2004)
    & ~unseen
]

val = df[
    df.date.dt.year.between(2005, 2010)
    & (df["end"].dt.year <= 2010)
    & ~unseen
]

test_time = df[
    (df.date.dt.year >= 2011)
    & df["gauge"].isin(train["gauge"])
]

test_station = df[
    (df.date.dt.year >= 2011)
    & unseen
]

assert train.date.max() < val.date.min()
assert val.date.max() < test_time.date.min()
assert not set(train.gauge) & set(test_station.gauge)

for name, part in [
    ("Train", train), ("Validation", val),
    ("Temporal test", test_time),
    ("Unseen-station test", test_station)
]:
    print(name, len(part), part.target.value_counts().to_dict())
    assert part.target.nunique() == 2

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
        max_depth=8,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42
    )
}

results = []

for name, model in models.items():
    model.fit(train[features], train.target)

    scores = model.predict_proba(val[features])[:, 1]

    threshold = max(
        np.arange(0.05, 0.96, 0.05),
        key=lambda t: balanced_accuracy_score(
            val.target, scores >= t
        )
    )

    results.append({
        "model": name,
        "validation_ap": float(
            average_precision_score(val.target, scores)
        ),
        "threshold": float(threshold)
    })

print("\n=== VALIDATION RESULTS ===")
print(pd.DataFrame(results).to_string(index=False))

selected = max(results, key=lambda r: r["validation_ap"])
model = models[selected["model"]]

def evaluate(part, baseline=False):
    scores = (
        np.full(len(part), train.target.mean())
        if baseline else
        model.predict_proba(part[features])[:, 1]
    )

    pred = (
        np.zeros(len(part), dtype=int)
        if baseline else
        (scores >= selected["threshold"]).astype(int)
    )

    return {
        "records": len(part),
        "accuracy": accuracy_score(part.target, pred),
        "precision": precision_score(part.target, pred, zero_division=0),
        "recall": recall_score(part.target, pred, zero_division=0),
        "f1": f1_score(part.target, pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(part.target, pred),
        "roc_auc": roc_auc_score(part.target, scores),
        "average_precision": average_precision_score(part.target, scores),
        "confusion_matrix": confusion_matrix(
            part.target, pred, labels=[0, 1]
        ).tolist()
    }

report = {
    "selected_model": selected,
    "validation": results,
    "temporal_test": evaluate(test_time),
    "unseen_station_test": evaluate(test_station),
    "temporal_majority_baseline": evaluate(test_time, True),
    "station_majority_baseline": evaluate(test_station, True)
}

print("\n=== FINAL SEVERITY RESULTS ===")
print(json.dumps(report, indent=2, default=float))

(BASE / "severity_report.json").write_text(
    json.dumps(report, indent=2, default=float)
)

print("\nSEVERITY MODEL EXPERIMENT COMPLETED")
print("Existing deployed model unchanged.")
