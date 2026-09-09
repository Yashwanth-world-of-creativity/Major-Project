import requests
import unittest

BASE_URL = "http://127.0.0.1:8000"

class TestBackendAPI(unittest.TestCase):
    def test_01_health_check(self):
        resp = requests.get(f"{BASE_URL}/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data.get("status"), "online")

    def test_02_recommendation_by_query(self):
        payload = {
            "query": "wireless headphones battery life",
            "top_k": 3
        }
        resp = requests.post(f"{BASE_URL}/api/v1/recommend", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data.get("success"))
        recs = data.get("recommendations", [])
        self.assertGreater(len(recs), 0)
        top = recs[0]
        self.assertIn("product_id", top)
        self.assertIn("match_percentage", top)
        self.assertIn("reason", top)

    def test_03_recommendation_by_page_context(self):
        payload = {
            "page_context": {
                "title": "Smart Watch Fitness Tracker Heart Rate Monitor",
                "description": "Waterproof smart watch with sleep tracker"
            },
            "top_k": 2
        }
        resp = requests.post(f"{BASE_URL}/api/v1/recommend", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data.get("success"))
        recs = data.get("recommendations", [])
        self.assertGreater(len(recs), 0)

    def test_04_invalid_input_handling(self):
        payload = {"query": "", "page_context": None}
        resp = requests.post(f"{BASE_URL}/api/v1/recommend", json=payload)
        self.assertEqual(resp.status_code, 400)
        data = resp.json()
        self.assertFalse(data.get("success"))
        self.assertEqual(data.get("error", {}).get("code"), "INVALID_INPUT")

    def test_05_feedback_logging(self):
        payload = {
            "product_id": "TEST_ASIN",
            "feedback_type": "useful",
            "query": "test headphones"
        }
        resp = requests.post(f"{BASE_URL}/api/v1/feedback", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data.get("success"))

if __name__ == "__main__":
    unittest.main()
