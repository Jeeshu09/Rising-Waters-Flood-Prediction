import os
from pathlib import Path
import json
import numpy as np

from sklearn.metrics import (
    precision_recall_curve, precision_score,
    recall_score, f1_score, fbeta_score,
    balanced_accuracy_score, average_precision_score,
    confusion_matrix
)

BASE = Path(os.environ.get(
    "RISING_WATERS_RESEARCH_DIR",
    str(Path(__file__).resolve().parent / "data")
)).expanduser()

with np.load(BASE / "highflow_dataset.npz") as data:
    X, y, dates = data["X"], data["y"], data["dates"]

val = (
    (dates >= np.datetime64("2005-01-01")) &
    (dates < np.datetime64("2011-01-01"))
)
test = dates >= np.datetime64("2011-01-01")

score = X[:, 0]

p, r, thresholds = precision_recall_curve(y[val], score[val])
p, r = p[:-1], r[:-1]

f2 = 5 * p * r / np.maximum(4 * p + r, 1e-10)
threshold = float(thresholds[np.argmax(f2)])
pred = score[test] >= threshold

def evaluate(y, pred, score):
    return {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "f2": float(fbeta_score(y, pred, beta=2, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "average_precision": float(average_precision_score(y, score)),
        "confusion_matrix": confusion_matrix(
            y, pred, labels=[0, 1]
        ).tolist()
    }

onset = score[test] <= np.float32(np.log(2))

report = {
    "threshold": threshold,
    "optimized_baseline": evaluate(y[test], pred, score[test]),
    "optimized_baseline_onset": evaluate(
        y[test][onset], pred[onset], score[test][onset]
    )
}

(BASE / "highflow_baseline_report.json").write_text(
    json.dumps(report, indent=2)
)

print("BASELINE EVALUATION COMPLETED")
