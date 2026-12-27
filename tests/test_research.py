import ast
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"


class ResearchTests(unittest.TestCase):

    def setUp(self):
        self.model = json.loads(
            (RESEARCH / "results/highflow_model_report.json").read_text()
        )
        self.baseline = json.loads(
            (RESEARCH / "results/highflow_baseline_report.json").read_text()
        )

    def test_research_scripts(self):
        scripts = list(RESEARCH.glob("*.py"))
        self.assertEqual(len(scripts), 6)
        for script in scripts:
            ast.parse(script.read_text())

    def test_report_validity(self):
        reports = list((RESEARCH / "results").glob("*.json"))
        self.assertEqual(len(reports), 4)
        for report in reports:
            self.assertIsInstance(json.loads(report.read_text()), dict)

    def test_temporal_test_size(self):
        result = self.model["temporal_test"]
        matrix = result["confusion_matrix"]

        self.assertEqual(result["records"], 512422)
        self.assertEqual(sum(map(sum, matrix)), result["records"])

    def test_metrics_consistency(self):
        results = [
            self.model["temporal_test"],
            self.model["persistence_baseline"],
            self.model["new_highflow_onset_test"],
            self.baseline["optimized_baseline"],
            self.baseline["optimized_baseline_onset"]
        ]

        for result in results:
            (tn, fp), (fn, tp) = result["confusion_matrix"]

            self.assertAlmostEqual(
                result["recall"], tp / (tp + fn)
            )
            self.assertAlmostEqual(
                result["precision"], tp / (tp + fp)
            )

    def test_fair_comparison(self):
        model = self.model["temporal_test"]["confusion_matrix"]
        base = self.baseline["optimized_baseline"]["confusion_matrix"]

        self.assertEqual(sum(model[0]), sum(base[0]))
        self.assertEqual(sum(model[1]), sum(base[1]))

    def test_documented_limitations(self):
        readme = (RESEARCH / "README.md").read_text()
        self.assertIn("not verified flood occurrence", readme)
        self.assertIn("not an operational flood warning system", readme)


if __name__ == "__main__":
    unittest.main()
