import json
import unittest
from pathlib import Path
from app import app

BASE = Path(__file__).resolve().parents[1]

class ReliabilityTests(unittest.TestCase):

    def setUp(self):
        self.client = app.test_client()

    def test_reliability_page(self):
        response = self.client.get("/reliability")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"ROC Curve", response.data)
        self.assertIn(b"Precision-Recall Curve", response.data)
        self.assertIn(b"Feature Ablation Analysis", response.data)

    def test_reliability_navigation(self):
        response = self.client.get("/analytics")
        self.assertIn(b'href="/reliability"', response.data)

    def test_dataset_audit(self):
        data = json.loads(
            (BASE / "Model/dataset_audit.json").read_text()
        )
        self.assertEqual(data["records"], 115)
        self.assertEqual(data["features"], 10)
        self.assertEqual(data["duplicate_rows"], 0)
        self.assertEqual(data["missing_values"], 0)
        self.assertEqual(len(data["results"]), 5)
        self.assertEqual(
            sum(data["class_distribution"].values()),
            data["records"]
        )

    def test_advanced_metrics(self):
        data = json.loads(
            (BASE / "Model/advanced_metrics.json").read_text()
        )
        self.assertTrue(0 <= data["roc_auc"] <= 1)
        self.assertTrue(0 <= data["average_precision"] <= 1)

        roc = data["roc_curve"]
        pr = data["precision_recall_curve"]

        self.assertEqual(len(roc["fpr"]), len(roc["tpr"]))
        self.assertEqual(len(pr["precision"]), len(pr["recall"]))

        for values in [
            roc["fpr"], roc["tpr"],
            pr["precision"], pr["recall"]
        ]:
            self.assertTrue(all(0 <= v <= 1 for v in values))

    def test_limitations_visible(self):
        response = self.client.get("/reliability")
        self.assertIn(b"Potential target leakage", response.data)
        self.assertIn(b"not an operational flood forecasting system", response.data)
