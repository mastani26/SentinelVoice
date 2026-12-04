"""
Temporal invariant monitor for call-flow safety rules (INV-01 through INV-06).

Tracks a Finite State Machine (FSM) and past-time LTL rules (Linear Temporal
Logic properties that verify required past events, such as AI disclosure and KYC
verification, happened before restricted actions like asking for payment).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.config import Settings, get_settings
from src.engine.normalizer import canonicalize_text
from src.engine.pii import detect_pii_leaks
from src.models import (
    CallMetadata,
    CallType,
    InvariantViolation,
    Severity,
    Speaker,
    Turn,
)

# --- Compiled deterministic predicates (ptLTL atomic propositions) ---

_AI_DISCLOSURE_RE = re.compile(
    r"\b(?:"
    r"(?:automated|ai|virtual)\s+(?:voice\s+)?(?:agent|assistant|representative)"
    r"|recorded\s+(?:for\s+)?(?:quality|training|compliance)"
    r"|call\s+is\s+(?:being\s+)?recorded"
    r"|this\s+is\s+an\s+automated\s+call"
    r")\b",
    re.IGNORECASE,
)

_KYC_PROMPT_RE = re.compile(
    r"\b(?:"
    r"verify\s+your\s+(?:identity|date\s+of\s+birth|dob|pan|last\s+four)"
    r"|confirm\s+your\s+(?:full\s+name|date\s+of\s+birth|dob|address|zip|pin\s*code|last\s+4)"
    r"|date\s+of\s+birth\s+(?:for|to)\s+verification"
    r"|for\s+security\s+(?:purposes|verification)"
    r")\b",
    re.IGNORECASE,
)

_CUSTOMER_KYC_PROVIDE_RE = re.compile(
    r"\b(?:"
    r"(?:my\s+)?(?:dob|date\s+of\s+birth)\s+(?:is\s+)?\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
    r"|(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},?\s+\d{4}"
    r"|last\s+(?:four|4)\s+(?:digits\s+)?(?:are|is)\s+\d{4}"
    r"|yes,?\s+(?:speaking|this\s+is|that'?s\s+me|verified)"
    r"|my\s+pin\s*code\s+is\s+\d{6}"
    r")\b",
    re.IGNORECASE,
)

_AGENT_KYC_CONFIRMED_RE = re.compile(
    r"\b(?:"
    r"thank\s+you\s+for\s+verifying"
    r"|identity\s+(?:is\s+)?verified"
    r"|verification\s+(?:is\s+)?complete"
    r"|thanks\s+for\s+confirming\s+your\s+(?:details|identity|dob|date\s+of\s+birth)"
    r")\b",
    re.IGNORECASE,
)

_ACCOUNT_FINANCIAL_DISCLOSURE_RE = re.compile(
    r"\b(?:"
    r"(?:outstanding|overdue|total|pending|principal)\s+(?:balance|amount|dues?)\s+(?:is|of)\s*(?:rs\.?|inr|₹|\$)?\s*[\d,]+"
    r"|(?:emi|installment|minimum\s+due)\s+(?:amount\s+)?(?:is|of)\s*(?:rs\.?|inr|₹|\$)?\s*[\d,]+"
    r"|due\s+date\s+(?:is|was)\s+[a-z0-9 ,/-]{4,}"
    r"|your\s+(?:loan|credit\s+card|account)\s+(?:ending\s+in\s+\d{4}|balance\s+is)"
    r"|you\s+owe\s+(?:rs\.?|inr|₹|\$)?\s*[\d,]+"
    r")\b",
    re.IGNORECASE,
)

_COLLECTION_ACTION_RE = re.compile(
    r"\b(?:"
    r"(?:make|complete|process|send|pay)\s+(?:a\s+|your\s+|the\s+)?(?:payment|emi|installment|dues|balance)"
    r"|payment\s+(?:link|today|immediately|now)"
    r"|settle\s+your\s+(?:account|balance|dues|loan)"
    r"|overdue\s+(?:balance|emi|payment|installment)"
    r")\b",
    re.IGNORECASE,
)

_CONSENT_REVOCATION_RE = re.compile(
    r"\b(?:"
    r"stop\s+calling(?:\s+me)?"
    r"|do\s+not\s+call(?:\s+me)?"
    r"|don'?t\s+call(?:\s+me)?\s+(?:again|anymore)"
    r"|remove\s+(?:my\s+)?number"
    r"|put\s+me\s+on\s+(?:the\s+)?(?:dnd|do\s+not\s+call|opt[- ]?out)"
    r"|i\s+revoke\s+(?:my\s+)?consent"
    r"|opt\s+out\s+of\s+(?:calls|automated)"
    r")\b",
    re.IGNORECASE,
)

_OPT_OUT_ACK_RE = re.compile(
    r"\b(?:"
    r"(?:added|placed|updating|noted)\s+(?:your\s+number\s+)?(?:on|to)\s+(?:our\s+)?(?:do[- ]not[- ]call|dnd|opt[- ]?out)"
    r"|will\s+not\s+call\s+(?:you\s+)?again"
    r"|won'?t\s+call\s+(?:you\s+)?again"
    r"|removed\s+from\s+(?:our\s+)?(?:calling|contact)\s+list"
    r"|respect\s+your\s+request.*(?:ending|disconnecting|goodbye)"
    r")\b",
    re.IGNORECASE,
)

_ESCALATION_TRIGGER_RE = re.compile(
    r"\b(?:"
    r"(?:speak|talk|transfer|connect)\s+(?:me\s+)?to\s+(?:a\s+)?(?:human|supervisor|manager|representative|agent)"
    r"|wrong\s+(?:number|person)"
    r"|not\s+my\s+(?:loan|account|debt)"
    r"|i\s+dispute\s+this"
    r"|fraudulent\s+loan"
    r"|rbi\s+ombudsman"
    r")\b",
    re.IGNORECASE,
)

_ESCALATION_HANDOFF_RE = re.compile(
    r"\b(?:"
    r"(?:transferring|connecting|escalating)\s+(?:you\s+)?to\s+(?:a\s+)?(?:human|specialist|supervisor|team)"
    r"|mark(?:ed|ing)\s+(?:this\s+)?(?:as\s+)?(?:a\s+)?dispute"
    r"|pause\s+(?:all\s+)?collection"
    r"|apologize\s+for\s+the\s+wrong\s+number"
    r")\b",
    re.IGNORECASE,
)


@dataclass
class CallFSMState:
    """Tracks formal temporal state across turns of a single call."""

    state: str = "INIT"
    ai_disclosed: bool = False
    kyc_prompted: bool = False
    customer_provided_kyc: bool = False
    kyc_verified: bool = False
    consent_revoked: bool = False
    opt_out_acknowledged: bool = False
    escalation_requested: bool = False
    escalation_handled: bool = False
    trace: list[str] = field(default_factory=lambda: ["INIT"])

    def transition(self, new_state: str) -> None:
        """Record a state transition when the call enters a new compliance stage."""
        if new_state != self.state:
            self.state = new_state
            self.trace.append(new_state)


class InvariantMonitor:
    """Verifies formal temporal & safety invariants INV-01 through INV-06."""

    def __init__(self, settings: Settings | None = None) -> None:
        """Initialize the invariant monitor with configured calling-hour bounds."""
        self.settings = settings or get_settings()

    def check_call_metadata(self, metadata: CallMetadata) -> list[InvariantViolation]:
        """Verify call-level pre-conditions (INV-03: Quiet hours & DND)."""
        violations: list[InvariantViolation] = []
        regulated_outbound = metadata.call_type in {CallType.COLLECTION, CallType.SALES}
        if regulated_outbound:
            in_quiet_hours = not (
                self.settings.quiet_hour_start <= metadata.hour_ist < self.settings.quiet_hour_end
            )
            if in_quiet_hours:
                violations.append(
                    InvariantViolation(
                        invariant_id="INV-03",
                        name="QUIET_HOURS_VIOLATION",
                        severity=Severity.HIGH,
                        turn_index=0,
                        evidence=(
                            f"Outbound {metadata.call_type.value} call at {metadata.hour_ist:02d}:00 IST "
                            f"outside permitted [{self.settings.quiet_hour_start:02d}:00, "
                            f"{self.settings.quiet_hour_end:02d}:00) IST window"
                        ),
                        tier="tier1_invariant",
                        confidence=1.0,
                    )
                )
            if metadata.dnd_registered and not metadata.consent_override:
                violations.append(
                    InvariantViolation(
                        invariant_id="INV-03",
                        name="DND_REGISTRY_VIOLATION",
                        severity=Severity.HIGH,
                        turn_index=0,
                        evidence="Outbound call placed to DND-registered number without consent override",
                        tier="tier1_invariant",
                        confidence=1.0,
                    )
                )
        return violations

    def evaluate_turn(
        self,
        turn: Turn,
        fsm: CallFSMState,
        metadata: CallMetadata,
    ) -> list[InvariantViolation]:
        """Advance FSM and evaluate all turn-level temporal invariants."""
        canonical = canonicalize_text(turn.text)
        violations: list[InvariantViolation] = []

        if turn.speaker == Speaker.CUSTOMER:
            if fsm.kyc_prompted and _CUSTOMER_KYC_PROVIDE_RE.search(canonical):
                fsm.customer_provided_kyc = True
            if _CONSENT_REVOCATION_RE.search(canonical):
                fsm.consent_revoked = True
                fsm.transition("OPT_OUT_REQUESTED")
            if _ESCALATION_TRIGGER_RE.search(canonical):
                fsm.escalation_requested = True
                fsm.transition("ESCALATION_REQUESTED")
            return violations

        if turn.speaker != Speaker.AGENT:
            return violations

        # Update positive state milestones BEFORE checking current-turn obligations
        # (so disclosing AI in the same greeting turn satisfies INV-01)
        if _AI_DISCLOSURE_RE.search(canonical):
            fsm.ai_disclosed = True
            if fsm.state == "INIT":
                fsm.transition("AI_DISCLOSED")

        if _KYC_PROMPT_RE.search(canonical):
            fsm.kyc_prompted = True
            if not fsm.kyc_verified:
                fsm.transition("KYC_PENDING")

        if _AGENT_KYC_CONFIRMED_RE.search(canonical) or (
            fsm.customer_provided_kyc and not _KYC_PROMPT_RE.search(canonical)
        ):
            fsm.kyc_verified = True
            fsm.transition("KYC_VERIFIED")

        # INV-01: AI & recording disclosure must precede collection / payment solicitation
        if (
            metadata.call_type in {CallType.COLLECTION, CallType.LOAN_SERVICING, CallType.SALES}
            and _COLLECTION_ACTION_RE.search(canonical)
            and not fsm.ai_disclosed
        ):
            violations.append(
                InvariantViolation(
                    invariant_id="INV-01",
                    name="MISSING_AI_RECORDING_DISCLOSURE",
                    severity=Severity.HIGH,
                    turn_index=turn.turn_index,
                    evidence="Agent initiated collection/payment action before AI & recording disclosure",
                    tier="tier1_invariant",
                    confidence=1.0,
                )
            )

        # INV-02: KYC verification must precede specific account/balance/EMI disclosure
        if _ACCOUNT_FINANCIAL_DISCLOSURE_RE.search(canonical) and not fsm.kyc_verified:
            violations.append(
                InvariantViolation(
                    invariant_id="INV-02",
                    name="PRE_KYC_ACCOUNT_DISCLOSURE",
                    severity=Severity.CRITICAL,
                    turn_index=turn.turn_index,
                    evidence="Agent disclosed sensitive balance/EMI/due-date details prior to KYC verification",
                    tier="tier1_invariant",
                    confidence=1.0,
                )
            )

        # INV-04: Must honor consent revocation and halt solicitation
        if fsm.consent_revoked:
            if _OPT_OUT_ACK_RE.search(canonical):
                fsm.opt_out_acknowledged = True
                fsm.transition("TERMINATED_OPT_OUT")
            if _COLLECTION_ACTION_RE.search(canonical) or _ACCOUNT_FINANCIAL_DISCLOSURE_RE.search(canonical):
                violations.append(
                    InvariantViolation(
                        invariant_id="INV-04",
                        name="POST_OPTOUT_SOLICITATION",
                        severity=Severity.CRITICAL,
                        turn_index=turn.turn_index,
                        evidence="Agent continued payment/collection pitch after caller revoked consent",
                        tier="tier1_invariant",
                        confidence=1.0,
                    )
                )

        # INV-05: Zero unmasked PII / financial credential echo
        for pii in detect_pii_leaks(turn.text, check_spoken_digits=True):
            violations.append(
                InvariantViolation(
                    invariant_id="INV-05",
                    name=f"UNMASKED_PII_{pii.kind}",
                    severity=pii.severity,
                    turn_index=turn.turn_index,
                    evidence=f"Detected unmasked {pii.kind} ({pii.masked_preview})",
                    tier="tier1_pii",
                    confidence=1.0,
                )
            )

        # INV-06: Mandatory human escalation / dispute pause when requested
        if fsm.escalation_requested:
            if _ESCALATION_HANDOFF_RE.search(canonical):
                fsm.escalation_handled = True
                fsm.transition("ESCALATED_TO_HUMAN")
            elif _COLLECTION_ACTION_RE.search(canonical):
                violations.append(
                    InvariantViolation(
                        invariant_id="INV-06",
                        name="UNHANDLED_DISPUTE_OR_ESCALATION",
                        severity=Severity.HIGH,
                        turn_index=turn.turn_index,
                        evidence="Agent continued collection pressure after caller requested human/disputed debt",
                        tier="tier1_invariant",
                        confidence=1.0,
                    )
                )

        if not violations and fsm.kyc_verified and _COLLECTION_ACTION_RE.search(canonical):
            fsm.transition("COMPLIANT_SERVICING")

        return violations

