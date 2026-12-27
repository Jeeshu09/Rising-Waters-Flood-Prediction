import unittest
from unittest.mock import patch
from app import app, FEATURES, dataset


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.valid = {
            key: str(dataset[key].iloc[0])
            for key in FEATURES
        }

    def test_home(self):
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_health(self):
        self.assertEqual(self.client.get("/health").json["status"], "ok")

    def test_valid_prediction(self):
        response = self.client.post("/predict", data=self.valid)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Model classified:", response.data)

    def test_missing_input(self):
        self.assertEqual(
            self.client.post("/predict", data={}).status_code, 400
        )

    def test_invalid_number(self):
        data = dict(self.valid, Temp="abc")
        self.assertEqual(
            self.client.post("/predict", data=data).status_code, 400
        )

    def test_nan(self):
        data = dict(self.valid, Temp="nan")
        self.assertEqual(
            self.client.post("/predict", data=data).status_code, 400
        )

    def test_infinity(self):
        data = dict(self.valid, Temp="inf")
        self.assertEqual(
            self.client.post("/predict", data=data).status_code, 400
        )

    def test_outside_dataset(self):
        data = dict(self.valid, Temp="100")
        self.assertEqual(
            self.client.post("/predict", data=data).status_code, 422
        )

    def test_security_headers(self):
        response = self.client.get("/")
        self.assertEqual(
            response.headers["X-Content-Type-Options"], "nosniff"
        )
        self.assertEqual(response.headers["X-Frame-Options"], "DENY")

    def test_method_restriction(self):
        self.assertEqual(self.client.get("/predict").status_code, 405)

    def test_flood_result(self):
        with patch("app.model.predict", return_value=[1]):
            response = self.client.post("/predict", data=self.valid)
            self.assertIn(b"Model classified: Flood", response.data)

    def test_no_flood_result(self):
        with patch("app.model.predict", return_value=[0]):
            response = self.client.post("/predict", data=self.valid)
            self.assertIn(b"Model classified: No flood", response.data)


if __name__ == "__main__":
    unittest.main()
