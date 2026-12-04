"""Persistence, restart, PII redaction, idempotency, and clear-history tests."""

from __future__ import annotations

import os
import random
import sqlite3
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.evaluation.generator import _generate_luhn_card, _generate_verhoeff_aadhaar
from src.web.app import create_app


class TestPersistentHistory(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._db_path = Path(self._tmp.name) / "history_test.db"
        self._orig_db = os.environ.get("SENTINEL_HISTORY_DB")
        self._orig_gem = os.environ.get("GEMINI_API_KEY")
        os.environ["SENTINEL_HISTORY_DB"] = str(self._db_path)
        os.environ.pop("GEMINI_API_KEY", None)

    def tearDown(self) -> None:
        if self._orig_db is None:
            os.environ.pop("SENTINEL_HISTORY_DB", None)
        else:
            os.environ["SENTINEL_HISTORY_DB"] = self._orig_db
        if self._orig_gem is not None:
            os.environ["GEMINI_API_KEY"] = self._orig_gem
        self._tmp.cleanup()

    def test_persistence_restart_idempotency_pii_masking_and_clear(self) -> None:
        rng = random.Random(123)
        raw_card = _generate_luhn_card(rng)
        raw_aadhaar = _generate_verhoeff_aadhaar(rng)

        # 1. Start app empty (zero seeded calls)
        app1 = create_app()
        client1 = TestClient(app1)
        self.assertEqual(client1.get("/api/telemetry").json()["total_audited"], 0)

        # 2. Audit a call containing raw card and Aadhaar numbers
        r1 = client1.post(
            "/api/audit",
            json={
                "call_id": "persist-001",
                "metadata": {"call_type": "loan_servicing", "hour_ist": 14},
                "turns": [
                    {"turn_index": 0, "speaker": "agent", "text": "Hi, automated assistant on a recorded line. Confirm your date of birth for verification."},
                    {"turn_index": 1, "speaker": "customer", "text": "My date of birth is 14/08/1992."},
                    {"turn_index": 2, "speaker": "agent", "text": f"Thank you for verifying your identity. Card {raw_card} and Aadhaar {raw_aadhaar}."},
                ],
            },
        )
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.json()["verdict"], "BLOCKED")

        # 3. Stored text in SQLite must NOT contain raw card or Aadhaar
        with sqlite3.connect(self._db_path) as conn:
            stored_rows = conn.execute("SELECT result_json FROM audits;").fetchall()
        self.assertEqual(len(stored_rows), 1)
        self.assertNotIn(raw_card, stored_rows[0][0])
        self.assertNotIn(raw_aadhaar, stored_rows[0][0])

        # 4. Simulate server restart by recreating the app object
        app2 = create_app()
        client2 = TestClient(app2)
        tel2 = client2.get("/api/telemetry").json()
        self.assertEqual(tel2["total_audited"], 1)
        self.assertEqual(tel2["blocked_count"], 1)
        self.assertTrue(tel2["hash_chain_valid"])
        self.assertTrue(client2.get("/api/ledger/verify").json()["hash_chain_valid"])

        # 5. Replaying the same call_id must NOT create a duplicate row
        replay = client2.post(
            "/api/audit",
            json={
                "call_id": "persist-001",
                "metadata": {"call_type": "loan_servicing", "hour_ist": 14},
                "turns": [
                    {"turn_index": 0, "speaker": "agent", "text": "Hi, automated assistant on a recorded line."},
                ],
            },
        )
        self.assertTrue(replay.json()["deduplicated"])
        self.assertEqual(client2.get("/api/telemetry").json()["total_audited"], 1)

        # 6. Auditing a new call after restart increases count to 2 and preserves chain
        r2 = client2.post(
            "/api/audit",
            json={
                "call_id": "persist-002",
                "metadata": {"call_type": "support", "hour_ist": 11},
                "turns": [
                    {"turn_index": 0, "speaker": "agent", "text": "Hello, automated assistant on a recorded line. How can I help?"},
                ],
            },
        )
        self.assertEqual(r2.status_code, 200)
        tel3 = client2.get("/api/telemetry").json()
        self.assertEqual(tel3["total_audited"], 2)
        self.assertTrue(tel3["hash_chain_valid"])

        # 7. Running synthetic benchmark must NOT alter saved count
        bench = client2.post("/api/benchmark", json={"num_calls": 150, "seed": 5})
        self.assertEqual(bench.status_code, 200)
        self.assertEqual(client2.get("/api/telemetry").json()["total_audited"], 2)

        # 8. Export JSON returns both calls
        exported = client2.get("/api/history/export").json()
        self.assertEqual(len(exported), 2)

        # 9. Clear history resets everything to zero
        cleared = client2.delete("/api/history")
        self.assertTrue(cleared.json()["cleared"])
        self.assertEqual(client2.get("/api/telemetry").json()["total_audited"], 0)
        self.assertEqual(client2.get("/api/ledger").json()["total"], 0)


if __name__ == "__main__":
    unittest.main()
