import unittest
import json
from pathlib import Path
from app import app

BASE = Path(__file__).resolve().parents[1]

class AnalyticsTests(unittest.TestCase):

    def setUp(self):
        self.client = app.test_client()

    def test_analytics_page(self):
        response = self.client.get("/analytics")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Model Comparison", response.data)
        self.assertIn(b"Feature Importance", response.data)
        self.assertIn(b"Model limitations", response.data)

    def test_analytics_navigation(self):
        response = self.client.get("/")
        self.assertIn(b"/analytics", response.data)

    def test_model_comparison(self):
        data = json.loads(
            (BASE / "Model/comparison.json").read_text()
        )
        self.assertEqual(len(data["results"]), 6)
        for result in data["results"]:
            self.assertTrue(0 <= result["accuracy"] <= 1)
            self.assertTrue(0 <= result["recall"] <= 1)

    def test_feature_importance(self):
        data = json.loads(
            (BASE / "Model/feature_importance.json").read_text()
        )
        self.assertEqual(len(data["features"]), 10)
        total = sum(
            item["importance"] for item in data["features"]
        )
        self.assertAlmostEqual(total, 1.0, places=5)
