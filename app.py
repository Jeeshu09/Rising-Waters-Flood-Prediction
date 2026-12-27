from pathlib import Path
import math
import os
import pickle

import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

BASE = Path(__file__).resolve().parent
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

FEATURES = [
    "Temp", "Humidity", "Cloud Cover", "ANNUAL",
    "Jan-Feb", "Mar-May", "Jun-Sep", "Oct-Dec",
    "avgjune", "sub"
]

with open(BASE / "Model/floods.save", "rb") as f:
    model = pickle.load(f)

with open(BASE / "Model/transform.save", "rb") as f:
    scaler = pickle.load(f)

dataset = pd.read_excel(BASE / "Dataset/flood dataset.xlsx")
RANGES = {
    field: (float(dataset[field].min()),
            float(dataset[field].max()))
    for field in FEATURES
}


@app.after_request
def security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/health")
def health():
    return jsonify(status="ok", mode="educational-demo")


@app.route("/predict", methods=["POST"])
def predict():
    values = []

    for field in FEATURES:
        try:
            value = float(request.form[field])
        except (KeyError, ValueError, OverflowError):
            return render_template(
                "home.html", error=f"Enter a valid value for {field}."
            ), 400

        if not math.isfinite(value):
            return render_template(
                "home.html", error=f"{field} must be a finite number."
            ), 400

        low, high = RANGES[field]
        if not low <= value <= high:
            return render_template(
                "home.html",
                error=f"{field} is outside the demo dataset range "
                      f"({low:.2f} to {high:.2f})."
            ), 422

        values.append(value)

    data = scaler.transform(np.array([values]))
    prediction = model.predict(data)[0]

    return render_template(
        "chance.html" if prediction == 1 else "no_chance.html"
    )



@app.get("/analytics")
def analytics():
    import json
    from pathlib import Path

    folder = Path(__file__).resolve().parent / "Model"

    def read_report(name):
        return json.loads((folder / name).read_text())

    labels = {
        "Temp": "Temperature",
        "Humidity": "Humidity",
        "Cloud Cover": "Cloud cover",
        "ANNUAL": "Annual rainfall",
        "Jan-Feb": "Jan-Feb rainfall",
        "Mar-May": "Mar-May rainfall",
        "Jun-Sep": "Jun-Sep rainfall",
        "Oct-Dec": "Oct-Dec rainfall",
        "avgjune": "Average June rainfall",
        "sub": "Subdivision rainfall"
    }

    return render_template(
        "analytics.html",
        comparison=read_report("comparison.json"),
        importance=read_report("feature_importance.json"),
        metrics=read_report("metrics.json"),
        labels=labels
    )


@app.route("/reliability")
def reliability():
    import json
    from pathlib import Path

    base = Path(__file__).resolve().parent

    metrics = json.loads(
        (base / "Model/advanced_metrics.json").read_text()
    )
    audit = json.loads(
        (base / "Model/dataset_audit.json").read_text()
    )

    def xy(x, y):
        return f"{60 + x * 340:.2f},{260 - y * 220:.2f}"

    roc = metrics["roc_curve"]
    roc_points = " ".join(
        xy(x, y) for x, y in zip(roc["fpr"], roc["tpr"])
    )

    pr = metrics["precision_recall_curve"]
    pairs = list(zip(pr["recall"], pr["precision"]))[::-1]

    points = [xy(*pairs[0])]
    for previous, current in zip(pairs, pairs[1:]):
        points.append(xy(previous[0], current[1]))
        points.append(xy(*current))

    prevalence = metrics["positive_prevalence"]

    return render_template(
        "reliability.html",
        metrics=metrics,
        audit=audit,
        roc_points=roc_points,
        pr_points=" ".join(points),
        pr_baseline=f"{xy(0, prevalence)} {xy(1, prevalence)}"
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port)
