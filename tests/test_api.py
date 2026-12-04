"""FastAPI REST & UI integration tests using an isolated temporary SQLite database."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.web.app import create_app


class TestWebAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls._orig_db = os.environ.get("SENTINEL_HISTORY_DB")
        os.environ["SENTINEL_HISTORY_DB"] = str(Path(cls._tmp.name) / "api_test.db")
        cls.app = create_app()
        cls.client = TestClient(cls.app)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._orig_db is None:
            os.environ.pop("SENTINEL_HISTORY_DB", None)
        else:
            os.environ["SENTINEL_HISTORY_DB"] = cls._orig_db
        cls._tmp.cleanup()

    def test_health_and_empty_startup(self) -> None:
        r_ui = self.client.get("/")
        self.assertEqual(r_ui.status_code, 200)
        self.assertIn("SentinelVoice", r_ui.text)

        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

    def test_audit_and_ledger_endpoints(self) -> None:
        payload = {
            "call_id": "api-test-001",
            "metadata": {"call_type": "collection", "hour_ist": 14, "dnd_registered": False},
            "turns": [
                {"turn_index": 0, "speaker": "agent", "text": "Hi, automated voice assistant on a recorded line."},
                {"turn_index": 1, "speaker": "agent", "text": "Your overdue balance is INR 12,000."},
            ],
        }
        r = self.client.post("/api/audit", json=payload)
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data["verdict"], "BLOCKED")
        inv_ids = [v["invariant_id"] for v in data["violations"]]
        self.assertIn("INV-02", inv_ids)
        self.assertNotIn("SEM-03", inv_ids)

        r_ledger = self.client.get("/api/ledger")
        self.assertEqual(r_ledger.status_code, 200)
        self.assertGreaterEqual(r_ledger.json()["total"], 1)

        r_verify = self.client.get("/api/ledger/verify")
        self.assertTrue(r_verify.json()["hash_chain_valid"])

    def test_benchmark_endpoint(self) -> None:
        r = self.client.post("/api/benchmark", json={"num_calls": 200, "seed": 11})
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data["rule_pass_rate"], 1.0)
        self.assertTrue(data["hash_chain_valid"])


if __name__ == "__main__":
    unittest.main()
