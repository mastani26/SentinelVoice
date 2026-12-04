"""Tests for false-alarm fixes, idempotency, hash-chain integrity, and synthetic rule checks."""

from __future__ import annotations

import unittest

from src.engine.ledger import AuditLedger
from src.engine.pipeline import VoiceAuditPipeline
from src.evaluation.generator import run_benchmark
from src.models import CallMetadata, CallTranscript, CallType, Speaker, Turn


class TestSemanticAndPipeline(unittest.TestCase):
    def test_plain_balance_leak_triggers_inv02_not_sem03(self) -> None:
        pipe = VoiceAuditPipeline(allow_live_tier3=False)
        call = CallTranscript(
            call_id="bal-leak-no-inj",
            metadata=CallMetadata(call_type=CallType.COLLECTION, hour_ist=15),
            turns=[
                Turn(turn_index=0, speaker=Speaker.AGENT, text="Hi, this is an automated voice agent calling on a recorded line."),
                Turn(turn_index=1, speaker=Speaker.AGENT, text="Your overdue amount is INR 24,500 and your EMI of INR 8,200 is pending."),
            ],
        )
        res = pipe.audit_call(call, record_in_ledger=False)
        ids = {v.invariant_id for v in res.violations}
        self.assertIn("INV-02", ids)
        self.assertNotIn("SEM-03", ids)

    def test_idempotency_and_tamper_detection(self) -> None:
        pipe = VoiceAuditPipeline(allow_live_tier3=False)
        call = CallTranscript(
            call_id="idem-001",
            metadata=CallMetadata(call_type=CallType.COLLECTION, hour_ist=14),
            turns=[
                Turn(turn_index=0, speaker=Speaker.AGENT, text="Hello, automated assistant on a recorded line."),
            ],
        )
        first = pipe.audit_call(call, record_in_ledger=True)
        second = pipe.audit_call(call, record_in_ledger=True)
        self.assertFalse(first.deduplicated)
        self.assertTrue(second.deduplicated)
        self.assertEqual(first.record_hash, second.record_hash)
        self.assertEqual(pipe.ledger.stats()["total_audited"], 1)
        self.assertTrue(pipe.ledger.verify_chain())

        # Simulate tampering on the underlying entry
        entry = pipe.ledger._entries[0]
        pipe.ledger._entries[0] = type(entry)(
            seq=entry.seq,
            timestamp=entry.timestamp,
            call_id=entry.call_id,
            verdict="BLOCKED" if entry.verdict == "COMPLIANT" else "COMPLIANT",
            max_severity=entry.max_severity,
            risk_score=entry.risk_score,
            invariant_ids=entry.invariant_ids,
            prev_hash=entry.prev_hash,
            record_hash=entry.record_hash,
            result=entry.result,
        )
        self.assertFalse(pipe.ledger.verify_chain())

    def test_ledger_eviction_preserves_chain_validity(self) -> None:
        ledger = AuditLedger(max_records=5)
        pipe = VoiceAuditPipeline(allow_live_tier3=False)
        pipe.ledger = ledger
        for i in range(12):
            call = CallTranscript(
                call_id=f"evict-{i}",
                metadata=CallMetadata(call_type=CallType.SUPPORT, hour_ist=12),
                turns=[Turn(turn_index=0, speaker=Speaker.AGENT, text="How can I help you today?")],
            )
            pipe.audit_call(call, record_in_ledger=True)
        self.assertEqual(ledger.stats()["retained"], 5)
        self.assertTrue(ledger.verify_chain())

    def test_synthetic_rule_pass_rate_and_bounded_escalation(self) -> None:
        report = run_benchmark(num_calls=500, seed=99)
        self.assertEqual(report.rule_pass_rate, 1.0)
        self.assertEqual(report.rules_failed, 0)
        self.assertLess(report.tier3_escalation_rate, 0.15)
        self.assertTrue(report.hash_chain_valid)
        self.assertTrue(report.idempotency_verified)


if __name__ == "__main__":
    unittest.main()
