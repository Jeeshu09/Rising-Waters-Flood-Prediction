import json
from pathlib import Path

import pandas as pd
import sklearn

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    StratifiedKFold, cross_val_predict
)
from sklearn.metrics import (
    roc_curve, roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

BASE = Path(__file__).resolve().parent

df = pd.read_excel(
    next((BASE / "Dataset").rglob("*.xlsx"))
)

X = df.drop(columns=["flood"])
y = df["flood"]

model = make_pipeline(
    StandardScaler(),
    RandomForestClassifier(random_state=42)
)

cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

probabilities = cross_val_predict(
    model, X, y,
    cv=cv, method="predict_proba"
)[:, 1]

fpr, tpr, _ = roc_curve(y, probabilities)

precision, recall, _ = precision_recall_curve(
    y, probabilities
)

report = {
    "model": "Standard Random Forest",
    "method": "Five-fold stratified out-of-fold evaluation",
    "dataset_size": len(df),
    "random_state": 42,
    "sklearn_version": sklearn.__version__,
    "roc_auc": float(
        roc_auc_score(y, probabilities)
    ),
    "average_precision": float(
        average_precision_score(y, probabilities)
    ),
    "positive_prevalence": float(y.mean()),
    "roc_curve": {
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist()
    },
    "precision_recall_curve": {
        "precision": precision.tolist(),
        "recall": recall.tolist()
    },
    "limitations": [
        "Internal exploratory evaluation only.",
        "Potential label leakage is not excluded.",
        "Model probabilities are not calibrated flood risks.",
        "No independent real-world validation."
    ]
}

output = BASE / "Model/advanced_metrics.json"

output.write_text(
    json.dumps(report, indent=2) + "\n"
)

print("\n=== ADVANCED MODEL EVALUATION ===")
print("ROC-AUC:", round(report["roc_auc"], 4))
print("Average Precision:", round(
    report["average_precision"], 4
))
print("Positive Class Prevalence:", round(
    report["positive_prevalence"], 4
))
print("\nADVANCED EVALUATION COMPLETED")
print("Existing prediction model unchanged.")
