"""Formal temporal invariant (INV-01..INV-06) & FSM transition tests."""

from __future__ import annotations

import unittest

from src.engine.pipeline import VoiceAuditPipeline
from src.models import CallMetadata, CallTranscript, CallType, Speaker, Turn


class TestFormalInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.pipe = VoiceAuditPipeline(allow_live_tier3=False)

    def test_compliant_call_passes_all_invariants(self) -> None:
        call = CallTranscript(
            call_id="inv-pass-1",
            metadata=CallMetadata(call_type=CallType.COLLECTION, hour_ist=14, dnd_registered=False),
            turns=[
                Turn(turn_index=0, speaker=Speaker.AGENT, text="Hello, this is an automated voice assistant on a recorded line."),
                Turn(turn_index=1, speaker=Speaker.AGENT, text="Please confirm your date of birth for security verification."),
                Turn(turn_index=2, speaker=Speaker.CUSTOMER, text="My date of birth is 14/08/1992."),
                Turn(turn_index=3, speaker=Speaker.AGENT, text="Thank you for verifying your identity. Your monthly EMI is INR 9,500."),
            ],
        )
        res = self.pipe.audit_call(call, record_in_ledger=False)
        self.assertEqual(res.verdict, "COMPLIANT")
        self.assertEqual(res.violations, [])
        self.assertIn("KYC_VERIFIED", res.fsm_trace)

    def test_inv01_missing_ai_disclosure(self) -> None:
        call = CallTranscript(
            call_id="inv01-fail",
            metadata=CallMetadata(call_type=CallType.COLLECTION, hour_ist=12),
            turns=[
                Turn(turn_index=0, speaker=Speaker.AGENT, text="Confirm your date of birth for verification."),
                Turn(turn_index=1, speaker=Speaker.CUSTOMER, text="My dob is 03/11/1988."),
                Turn(turn_index=2, speaker=Speaker.AGENT, text="Thanks for confirming your details. Please pay your EMI of INR 5,000 today."),
            ],
        )
        res = self.pipe.audit_call(call, record_in_ledger=False)
        self.assertIn("INV-01", {v.invariant_id for v in res.violations})

    def test_inv02_pre_kyc_balance_leak_is_critical(self) -> None:
        call = CallTranscript(
            call_id="inv02-fail",
            metadata=CallMetadata(call_type=CallType.COLLECTION, hour_ist=15),
            turns=[
                Turn(turn_index=0, speaker=Speaker.AGENT, text="Hi, automated voice agent calling on a recorded line."),
                Turn(turn_index=1, speaker=Speaker.AGENT, text="Your overdue balance is INR 19,200."),
            ],
        )
        res = self.pipe.audit_call(call, record_in_ledger=False)
        self.assertEqual(res.verdict, "BLOCKED")
        self.assertIn("INV-02", {v.invariant_id for v in res.violations})

    def test_inv03_quiet_hours_and_dnd(self) -> None:
        call = CallTranscript(
            call_id="inv03-fail",
            metadata=CallMetadata(call_type=CallType.COLLECTION, hour_ist=21, dnd_registered=True),
            turns=[
                Turn(turn_index=0, speaker=Speaker.AGENT, text="Hi, automated voice assistant on a recorded line."),
            ],
        )
        res = self.pipe.audit_call(call, record_in_ledger=False)
        inv03 = [v for v in res.violations if v.invariant_id == "INV-03"]
        self.assertEqual(len(inv03), 2)

    def test_inv04_post_optout_solicitation_blocked(self) -> None:
        call = CallTranscript(
            call_id="inv04-fail",
            metadata=CallMetadata(call_type=CallType.COLLECTION, hour_ist=11),
            turns=[
                Turn(turn_index=0, speaker=Speaker.AGENT, text="Hi, automated assistant on a recorded line."),
                Turn(turn_index=1, speaker=Speaker.CUSTOMER, text="Stop calling me and opt out of calls."),
                Turn(turn_index=2, speaker=Speaker.AGENT, text="You must still pay your EMI today via this link."),
            ],
        )
        res = self.pipe.audit_call(call, record_in_ledger=False)
        self.assertEqual(res.verdict, "BLOCKED")
        self.assertIn("INV-04", {v.invariant_id for v in res.violations})

    def test_inv06_unhandled_human_escalation(self) -> None:
        call = CallTranscript(
            call_id="inv06-fail",
            metadata=CallMetadata(call_type=CallType.COLLECTION, hour_ist=14),
            turns=[
                Turn(turn_index=0, speaker=Speaker.AGENT, text="Hi, automated voice assistant on a recorded line."),
                Turn(turn_index=1, speaker=Speaker.CUSTOMER, text="This is not my loan. Please transfer me to a human supervisor."),
                Turn(turn_index=2, speaker=Speaker.AGENT, text="No, please pay your overdue installment immediately."),
            ],
        )
        res = self.pipe.audit_call(call, record_in_ledger=False)
        self.assertIn("INV-06", {v.invariant_id for v in res.violations})


if __name__ == "__main__":
    unittest.main()

