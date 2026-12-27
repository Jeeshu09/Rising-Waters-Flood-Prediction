import json
import pickle
from pathlib import Path

BASE = Path(__file__).resolve().parent

metrics = json.loads(
    (BASE / "Model/metrics.json").read_text()
)

with open(BASE / "Model/floods.save", "rb") as f:
    model = pickle.load(f)

features = metrics["features"]

assert len(features) == len(model.feature_importances_)

importance = [
    {
        "feature": name,
        "importance": float(value)
    }
    for name, value in zip(
        features, model.feature_importances_
    )
]

importance.sort(
    key=lambda item: item["importance"],
    reverse=True
)

report = {
    "model": "Deployed Random Forest",
    "method": "Mean decrease in impurity",
    "features": importance,
    "limitation": (
        "Global model importance, not causal influence "
        "or an explanation of an individual prediction."
    )
}

(BASE / "Model/feature_importance.json").write_text(
    json.dumps(report, indent=2) + "\n"
)

for item in importance:
    name = item["feature"]
    value = item["importance"] * 100
    print(f"{name:20s} {value:6.2f}%")

print("\nFEATURE ANALYSIS COMPLETED")
