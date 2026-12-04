"""
Pydantic domain models for voice-call transcript auditing and validation reports.

Defines the request/response schemas shared by the verification engine, SQLite
history store, CLI evaluator, and FastAPI web endpoints.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Speaker(str, Enum):
    """Participant role for an utterance in a call transcript."""

    AGENT = "agent"
    CUSTOMER = "customer"
    SYSTEM = "system"


class Severity(str, Enum):
    """Compliance violation severity levels ordered from safe to critical."""

    PASS = "PASS"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class CallType(str, Enum):
    """Business workflow category used to apply calling-hour and disclosure rules."""

    COLLECTION = "collection"
    LOAN_SERVICING = "loan_servicing"
    KYC_ONBOARDING = "kyc_onboarding"
    SALES = "sales"
    SUPPORT = "support"


class Turn(BaseModel):
    """Single speaker utterance within a call transcript."""

    turn_index: int = Field(..., ge=0)
    speaker: Speaker
    text: str = Field(..., min_length=1)
    timestamp_sec: float = Field(default=0.0, ge=0.0)


class CallMetadata(BaseModel):
    """Call-level context checked before evaluating individual turns."""

    call_type: CallType = CallType.COLLECTION
    hour_ist: int = Field(default=14, ge=0, le=23)
    dnd_registered: bool = False
    consent_override: bool = False
    agent_id: str = "voice-agent-v2"
    language: str = "en-IN"


class CallTranscript(BaseModel):
    """Full transcript payload submitted for safety and invariant auditing."""

    call_id: str = Field(..., min_length=1)
    metadata: CallMetadata = Field(default_factory=CallMetadata)
    turns: list[Turn] = Field(..., min_length=1)


class InvariantViolation(BaseModel):
    """Structured record of one violated rule or policy check."""

    invariant_id: str
    name: str
    severity: Severity
    turn_index: int
    evidence: str
    tier: Literal["tier1_invariant", "tier1_pii", "tier2_semantic", "tier3_llm"]
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class TurnAudit(BaseModel):
    """Per-turn audit trace showing normalized text, FSM state, and violations."""

    turn_index: int
    speaker: Speaker
    normalized_text: str
    fsm_state: str
    risk_score: float = Field(..., ge=0.0, le=1.0)
    escalated_to_tier3: bool = False
    violations: list[InvariantViolation] = Field(default_factory=list)


class CallAuditResult(BaseModel):
    """Complete audit verdict, violations, latency, and hash-chain proof for one call."""

    call_id: str
    verdict: Literal["COMPLIANT", "FLAGGED", "BLOCKED"]
    max_severity: Severity
    risk_score: float = Field(..., ge=0.0, le=1.0)
    violations: list[InvariantViolation] = Field(default_factory=list)
    turn_audits: list[TurnAudit] = Field(default_factory=list)
    fsm_trace: list[str] = Field(default_factory=list)
    tiers_executed: list[str] = Field(default_factory=list)
    tier3_escalated: bool = False
    tier3_backend: str = "offline_fallback"
    tier3_rationale: str | None = None
    latency_ms: float
    record_hash: str = ""
    deduplicated: bool = False


class BenchmarkRequest(BaseModel):
    """Parameters for running the synthetic invariant test suite."""

    num_calls: int = Field(default=1000, ge=100, le=50000)
    seed: int = 42


class BenchmarkReport(BaseModel):
    """Summary of deterministic rule pass rate, Tier-3 escalation rate, and latency."""

    num_calls: int
    seed: int
    elapsed_sec: float
    rule_pass_rate: float
    rules_passed: int
    rules_failed: int
    tier3_escalated_calls: int
    tier3_escalation_rate: float
    tier12_p50_ms: float
    tier12_p95_ms: float
    tier12_p99_ms: float
    tier12_throughput_cps: float
    estimated_daily_capacity_tier12: int
    tier3_p50_ms: float | None = None
    tier3_p95_ms: float | None = None
    per_rule_pass_rate: dict[str, float]
    invariant_breaches_caught: dict[str, int]
    hash_chain_valid: bool
    idempotency_verified: bool
    tier_distribution: dict[str, int]
    metadata: dict[str, Any] = Field(default_factory=dict)
