import os
from pathlib import Path
import json
import numpy as np

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, fbeta_score, balanced_accuracy_score,
    roc_auc_score, average_precision_score,
    precision_recall_curve, confusion_matrix
)

BASE = Path(os.environ.get(
    "RISING_WATERS_RESEARCH_DIR",
    str(Path(__file__).resolve().parent / "data")
)).expanduser()

with np.load(BASE / "highflow_dataset.npz") as data:
    X = data["X"]
    y = data["y"]
    dates = data["dates"]

train = dates < np.datetime64("2005-01-01")
val = (
    (dates >= np.datetime64("2005-01-01")) &
    (dates < np.datetime64("2011-01-01"))
)
test = dates >= np.datetime64("2011-01-01")

def evaluate(y, pred, score):
    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "records": len(y),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "f2": float(fbeta_score(y, pred, beta=2, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, score)),
        "average_precision": float(average_precision_score(y, score)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]
    }

def select_threshold(y, score):
    p, r, thresholds = precision_recall_curve(y, score)
    p, r = p[:-1], r[:-1]
    f2 = 5 * p * r / np.maximum(4 * p + r, 1e-10)
    return float(thresholds[np.argmax(f2)])

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=300)
    ),
    "Histogram Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=31,
        learning_rate=0.1,
        random_state=42
    )
}

validation = {}

for name, model in models.items():

    print("\nTraining:", name, flush=True)
    model.fit(X[train], y[train])

    score = model.predict_proba(X[val])[:, 1]
    threshold = select_threshold(y[val], score)

    validation[name] = {
        "threshold": threshold,
        **evaluate(y[val], score >= threshold, score)
    }

    print("Validation AP:",
          round(validation[name]["average_precision"], 4),
          flush=True)

selected = max(
    validation,
    key=lambda n: validation[n]["average_precision"]
)

model = models[selected]
threshold = validation[selected]["threshold"]

score = model.predict_proba(X[test])[:, 1]
pred = score >= threshold

current_high = X[test, 0] > np.float32(np.log(2))
onset = ~current_high

report = {
    "selected_model": selected,
    "selected_threshold": threshold,
    "validation": validation,
    "temporal_test": evaluate(y[test], pred, score),
    "persistence_baseline": evaluate(
        y[test], current_high, X[test, 0]
    ),
    "new_highflow_onset_test": evaluate(
        y[test][onset], pred[onset], score[onset]
    ),
    "limitations": [
        "High-flow exceedance is a proxy, not observed flood occurrence.",
        "Thresholds are catchment-specific training-period 95th percentiles.",
        "Retrospective temporal validation only.",
        "Not validated on independent previously unseen catchments.",
        "Not suitable as an operational flood warning system."
    ]
}

(BASE / "highflow_model_report.json").write_text(
    json.dumps(report, indent=2)
)

print("\n=== FINAL RESULTS ===")
print("Selected model:", selected)
print("Threshold:", round(threshold, 4))

for key in [
    "temporal_test",
    "persistence_baseline",
    "new_highflow_onset_test"
]:
    result = report[key]
    print("\n", key.upper())
    for metric, value in result.items():
        print(metric, ":",
              round(value, 4) if isinstance(value, float) else value)

print("\nHIGH-FLOW MODEL EXPERIMENT COMPLETED")
print("Existing deployed model unchanged.")
