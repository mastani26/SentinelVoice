"""
Tamper-evident audit ledger with idempotent call deduplication.

A hash chain links each audit record to the previous record's SHA-256 hash so
modifying or deleting any past verdict breaks verification.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import deque
from dataclasses import dataclass

from src.models import CallAuditResult


@dataclass(frozen=True)
class LedgerEntry:
    """Single immutable node in the in-memory audit hash chain."""

    seq: int
    timestamp: float
    call_id: str
    verdict: str
    max_severity: str
    risk_score: float
    invariant_ids: tuple[str, ...]
    prev_hash: str
    record_hash: str
    result: CallAuditResult


def compute_record_hash(
    seq: int,
    timestamp: float,
    call_id: str,
    verdict: str,
    max_severity: str,
    risk_score: float,
    invariant_ids: tuple[str, ...],
    prev_hash: str,
) -> str:
    """Compute a deterministic SHA-256 hash linking an audit record to prev_hash."""
    payload = json.dumps(
        {
            "seq": seq,
            "timestamp": round(timestamp, 6),
            "call_id": call_id,
            "verdict": verdict,
            "max_severity": max_severity,
            "risk_score": round(risk_score, 4),
            "invariant_ids": list(invariant_ids),
            "prev_hash": prev_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class AuditLedger:
    """Thread-safe in-memory ledger guaranteeing idempotency and hash-chain integrity."""

    def __init__(self, max_records: int = 20000) -> None:
        """Initialize an empty ledger with a bounded in-memory retention cap."""
        self.max_records = max_records
        self._lock = threading.Lock()
        self._entries: deque[LedgerEntry] = deque()
        self._by_call_id: dict[str, LedgerEntry] = {}
        self._seq = 0
        self._anchor_hash = "0" * 64
        self._last_hash = "0" * 64

    def record(self, result: CallAuditResult) -> tuple[CallAuditResult, LedgerEntry | None]:
        """Append an audit result idempotently; return (result, new_entry_or_None)."""
        with self._lock:
            existing = self._by_call_id.get(result.call_id)
            if existing is not None:
                cached = existing.result.model_copy(
                    update={"deduplicated": True, "record_hash": existing.record_hash}
                )
                return cached, None

            self._seq += 1
            ts = time.time()
            inv_ids = tuple(sorted({v.invariant_id for v in result.violations}))
            rec_hash = compute_record_hash(
                seq=self._seq,
                timestamp=ts,
                call_id=result.call_id,
                verdict=result.verdict,
                max_severity=result.max_severity.value,
                risk_score=result.risk_score,
                invariant_ids=inv_ids,
                prev_hash=self._last_hash,
            )

            stored_result = result.model_copy(
                update={"record_hash": rec_hash, "deduplicated": False}
            )
            entry = LedgerEntry(
                seq=self._seq,
                timestamp=ts,
                call_id=result.call_id,
                verdict=result.verdict,
                max_severity=result.max_severity.value,
                risk_score=result.risk_score,
                invariant_ids=inv_ids,
                prev_hash=self._last_hash,
                record_hash=rec_hash,
                result=stored_result,
            )

            if len(self._entries) >= self.max_records:
                evicted = self._entries.popleft()
                self._anchor_hash = evicted.record_hash
                self._by_call_id.pop(evicted.call_id, None)

            self._entries.append(entry)
            self._by_call_id[result.call_id] = entry
            self._last_hash = rec_hash
            return stored_result, entry

    def restore(
        self,
        entries: list[LedgerEntry],
        anchor_hash: str,
        seq_counter: int,
    ) -> None:
        """Restore previously persisted entries with their original hashes and sequence."""
        with self._lock:
            self._entries.clear()
            self._by_call_id.clear()
            self._anchor_hash = anchor_hash
            self._seq = seq_counter
            self._last_hash = anchor_hash
            for entry in entries[-self.max_records :]:
                self._entries.append(entry)
                self._by_call_id[entry.call_id] = entry
                self._last_hash = entry.record_hash
            if self._entries:
                self._anchor_hash = self._entries[0].prev_hash

    def verify_chain(self) -> bool:
        """Recompute SHA-256 links across retained entries to prove zero tampering."""
        with self._lock:
            expected_prev = self._anchor_hash
            for entry in self._entries:
                if entry.prev_hash != expected_prev:
                    return False
                recomputed = compute_record_hash(
                    seq=entry.seq,
                    timestamp=entry.timestamp,
                    call_id=entry.call_id,
                    verdict=entry.verdict,
                    max_severity=entry.max_severity,
                    risk_score=entry.risk_score,
                    invariant_ids=entry.invariant_ids,
                    prev_hash=expected_prev,
                )
                if recomputed != entry.record_hash:
                    return False
                expected_prev = entry.record_hash
            return True

    def recent(self, limit: int = 100, severity: str | None = None) -> list[CallAuditResult]:
        """Return newest retained audit results, optionally filtered by severity."""
        with self._lock:
            items = list(self._entries)
        items.reverse()
        if severity and severity.upper() != "ALL":
            target = severity.upper()
            items = [e for e in items if e.max_severity == target]
        return [e.result for e in items[:limit]]

    def contains(self, call_id: str) -> bool:
        """Check whether call_id is currently present in the in-memory lookup map."""
        with self._lock:
            return call_id in self._by_call_id

    def stats(self) -> dict[str, int | str]:
        """Return total audited sequence count, retained count, anchor hash, and head hash."""
        with self._lock:
            return {
                "total_audited": self._seq,
                "retained": len(self._entries),
                "anchor_hash": self._anchor_hash,
                "head_hash": self._last_hash,
            }

    def clear(self) -> None:
        """Reset all in-memory entries, lookup indices, sequence, and hashes."""
        with self._lock:
            self._entries.clear()
            self._by_call_id.clear()
            self._seq = 0
            self._anchor_hash = "0" * 64
            self._last_hash = "0" * 64
