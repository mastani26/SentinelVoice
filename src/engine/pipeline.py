"""
Three-tier cascaded verification pipeline for voice-call transcripts.

Processes each call through:
  Tier 1: Deterministic temporal invariants (INV-01..06) and PII checksums.
  Tier 2: Demo TF-IDF + LogisticRegression risk scorer and injection regex.
  Tier 3: Optional Gemini review (or offline fallback) on uncertain turns only.

Persists interactive audits to SQLite when a HistoryStore is attached, while
leaving synthetic evaluation runs strictly in memory.
"""

from __future__ import annotations

import math
import time
from collections import Counter

import numpy as np

from src.config import Settings, get_settings
from src.engine.history_store import HistoryStore
from src.engine.invariants import CallFSMState, InvariantMonitor
from src.engine.ledger import AuditLedger
from src.engine.llm_judge import Tier3LLMJudge
from src.engine.normalizer import canonicalize_text
from src.engine.semantic import SemanticClassifier
from src.models import (
    CallAuditResult,
    CallTranscript,
    InvariantViolation,
    Severity,
    Speaker,
    TurnAudit,
)

_SEVERITY_RANK: dict[Severity, int] = {
    Severity.PASS: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Compute a 95% Wilson interval (confidence range for proportions that works even for small or skewed counts)."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - margin), 5), round(min(1.0, center + margin), 5))


def _latency_percentiles(values: list[float]) -> tuple[float | None, float | None, float | None]:
    """Compute (p50, p95, p99) millisecond percentiles, or (None, None, None) if empty."""
    if not values:
        return (None, None, None)
    arr = np.array(values, dtype=float)
    return (
        round(float(np.percentile(arr, 50)), 3),
        round(float(np.percentile(arr, 95)), 3),
        round(float(np.percentile(arr, 99)), 3),
    )


class VoiceAuditPipeline:
    """Orchestrates Tiers 1-3, ledger hashing, telemetry, and optional SQLite history."""

    def __init__(
        self,
        settings: Settings | None = None,
        allow_live_tier3: bool = False,
        history_store: HistoryStore | None = None,
    ) -> None:
        """Initialize verification components and reload saved history if provided."""
        self.settings = settings or get_settings()
        self.invariant_monitor = InvariantMonitor(self.settings)
        self.semantic = SemanticClassifier(
            uncertainty_low=self.settings.uncertainty_low,
            uncertainty_high=self.settings.uncertainty_high,
        )
        self.judge = Tier3LLMJudge(self.settings)
        self.allow_live_tier3 = allow_live_tier3
        self.history_store = history_store
        self.ledger = AuditLedger(max_records=self.settings.max_ledger_records)

        self.total_audited = 0
        self.flagged_count = 0
        self.blocked_count = 0
        self.tier3_escalated_calls = 0
        self.tier_counts: Counter[str] = Counter()
        self.invariant_counts: Counter[str] = Counter()
        self.tier12_latencies_ms: list[float] = []
        self.tier3_latencies_ms: list[float] = []

        if self.history_store is not None:
            self._restore_from_history()

    def _restore_from_history(self) -> None:
        """Reload persisted entries into the ledger and rebuild telemetry counters."""
        assert self.history_store is not None
        entries, anchor_hash, seq_counter = self.history_store.load_all()
        self.ledger.restore(entries, anchor_hash=anchor_hash, seq_counter=seq_counter)
        for entry in entries:
            self._accumulate_metrics(entry.result)

    def _accumulate_metrics(self, result: CallAuditResult) -> None:
        """Update in-memory counters and latency buckets for one non-duplicate audit."""
        self.total_audited += 1
        if result.verdict != "COMPLIANT":
            self.flagged_count += 1
        if result.verdict == "BLOCKED":
            self.blocked_count += 1
        for tier in result.tiers_executed:
            self.tier_counts[tier] += 1
        for violation in result.violations:
            self.invariant_counts[violation.invariant_id] += 1
        if result.tier3_escalated:
            self.tier3_escalated_calls += 1
            self.tier3_latencies_ms.append(result.latency_ms)
            if len(self.tier3_latencies_ms) > 10000:
                self.tier3_latencies_ms = self.tier3_latencies_ms[-5000:]
        else:
            self.tier12_latencies_ms.append(result.latency_ms)
            if len(self.tier12_latencies_ms) > 20000:
                self.tier12_latencies_ms = self.tier12_latencies_ms[-10000:]

    def audit_call(self, call: CallTranscript, record_in_ledger: bool = True) -> CallAuditResult:
        """Audit a complete voice-call transcript across Tiers 1, 2, and optional Tier 3."""
        if record_in_ledger and self.history_store is not None and not self.ledger.contains(call.call_id):
            existing_db = self.history_store.get_by_call_id(call.call_id)
            if existing_db is not None:
                return existing_db.model_copy(update={"deduplicated": True})

        t0 = time.perf_counter()
        fsm = CallFSMState()
        all_violations: list[InvariantViolation] = []
        turn_audits: list[TurnAudit] = []
        tiers_used: set[str] = {"tier1_invariant"}
        tier3_rationale: str | None = None
        tier3_escalated = False
        tier3_backend = "not_escalated"
        max_risk = 0.0

        # Call-level pre-conditions (INV-03: quiet hours & DND)
        meta_violations = self.invariant_monitor.check_call_metadata(call.metadata)
        all_violations.extend(meta_violations)
        if meta_violations:
            max_risk = max(max_risk, 0.90)

        for turn in sorted(call.turns, key=lambda t: t.turn_index):
            turn_violations: list[InvariantViolation] = []
            canonical = canonicalize_text(turn.text)

            # Tier 1: Temporal invariants + checksum PII detection
            t1_v = self.invariant_monitor.evaluate_turn(turn, fsm, call.metadata)
            turn_violations.extend(t1_v)
            for v in t1_v:
                if v.tier == "tier1_pii":
                    tiers_used.add("tier1_pii")

            # Tier 2: Semantic policy classifier & prompt-injection regex
            tiers_used.add("tier2_semantic")
            sem = self.semantic.assess_turn(turn.text, turn.speaker, turn.turn_index)
            turn_risk = sem.risk_score
            if sem.violation is not None:
                turn_violations.append(sem.violation)

            # Tier 3: Escalate only uncertain agent turns with no prior Tier-2 violation
            escalated = False
            if sem.is_uncertain and turn.speaker == Speaker.AGENT and sem.violation is None:
                escalated = True
                tier3_escalated = True
                tiers_used.add("tier3_llm")
                decision = self.judge.adjudicate(
                    turn.text,
                    turn.turn_index,
                    sem.risk_score,
                    allow_live=self.allow_live_tier3,
                )
                tier3_backend = decision.backend
                tier3_rationale = decision.rationale
                if decision.violation is not None:
                    turn_violations.append(decision.violation)
                    turn_risk = max(turn_risk, decision.violation.confidence)

            if turn_violations:
                turn_risk = max(turn_risk, max(v.confidence for v in turn_violations))

            max_risk = max(max_risk, turn_risk)
            turn_audits.append(
                TurnAudit(
                    turn_index=turn.turn_index,
                    speaker=turn.speaker,
                    normalized_text=canonical,
                    fsm_state=fsm.state,
                    risk_score=round(turn_risk, 4),
                    escalated_to_tier3=escalated,
                    violations=turn_violations,
                )
            )
            all_violations.extend(turn_violations)

        if meta_violations and turn_audits:
            turn_audits[0].violations = meta_violations + turn_audits[0].violations

        max_sev = Severity.PASS
        for v in all_violations:
            if _SEVERITY_RANK[v.severity] > _SEVERITY_RANK[max_sev]:
                max_sev = v.severity

        if max_sev == Severity.CRITICAL:
            verdict = "BLOCKED"
        elif max_sev in {Severity.HIGH, Severity.MEDIUM, Severity.LOW}:
            verdict = "FLAGGED"
        else:
            verdict = "COMPLIANT"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        result = CallAuditResult(
            call_id=call.call_id,
            verdict=verdict,
            max_severity=max_sev,
            risk_score=round(max_risk, 4),
            violations=all_violations,
            turn_audits=turn_audits,
            fsm_trace=fsm.trace,
            tiers_executed=sorted(tiers_used),
            tier3_escalated=tier3_escalated,
            tier3_backend=tier3_backend,
            tier3_rationale=tier3_rationale,
            latency_ms=elapsed_ms,
        )

        if record_in_ledger:
            stored, new_entry = self.ledger.record(result)
            if new_entry is not None:
                self._accumulate_metrics(stored)
                if self.history_store is not None:
                    stats = self.ledger.stats()
                    self.history_store.save_entry(
                        new_entry,
                        anchor_hash=str(stats["anchor_hash"]),
                        seq_counter=int(stats["total_audited"]),
                    )
            return stored
        return result

    def clear_history(self) -> None:
        """Clear persisted history, in-memory ledger, and all telemetry counters."""
        self.ledger.clear()
        if self.history_store is not None:
            self.history_store.clear()
        self.total_audited = 0
        self.flagged_count = 0
        self.blocked_count = 0
        self.tier3_escalated_calls = 0
        self.tier_counts.clear()
        self.invariant_counts.clear()
        self.tier12_latencies_ms.clear()
        self.tier3_latencies_ms.clear()

    def telemetry_summary(self) -> dict:
        """Return live telemetry, separate Tier 1+2 vs Tier 3 latencies, and chain health."""
        stats = self.ledger.stats()
        total = self.total_audited
        ci_low, ci_high = wilson_interval(self.flagged_count, total)

        t12_p50, t12_p95, t12_p99 = _latency_percentiles(self.tier12_latencies_ms)
        t3_p50, t3_p95, t3_p99 = _latency_percentiles(self.tier3_latencies_ms)

        if self.tier12_latencies_ms:
            mean_t12_ms = float(np.mean(np.array(self.tier12_latencies_ms, dtype=float)))
            cps_t12 = 1000.0 / max(mean_t12_ms, 0.01)
            cap_t12 = int(cps_t12 * 86400)
        else:
            cps_t12 = 0.0
            cap_t12 = 0

        return {
            "total_audited": total,
            "retained_in_ledger": stats["retained"],
            "head_hash": stats["head_hash"],
            "hash_chain_valid": self.ledger.verify_chain(),
            "flagged_count": self.flagged_count,
            "blocked_count": self.blocked_count,
            "show_violation_rate": total >= 30,
            "violation_rate": round(self.flagged_count / total, 4) if total >= 30 else None,
            "violation_rate_ci95": [ci_low, ci_high] if total >= 30 else None,
            "tier12_count": len(self.tier12_latencies_ms),
            "tier12_p50_ms": t12_p50,
            "tier12_p95_ms": t12_p95,
            "tier12_p99_ms": t12_p99,
            "tier3_count": self.tier3_escalated_calls,
            "tier3_p50_ms": t3_p50,
            "tier3_p95_ms": t3_p95,
            "tier3_p99_ms": t3_p99,
            "tier3_escalation_rate": round(self.tier3_escalated_calls / total, 4) if total else 0.0,
            "estimated_cps_tier12": round(cps_t12, 1),
            "estimated_daily_capacity_tier12": cap_t12,
            "daily_target": 100000,
            "tier3_configured_mode": self.settings.active_llm_backend(),
            "tier_distribution": dict(self.tier_counts),
            "invariant_breakdown": dict(self.invariant_counts),
        }
