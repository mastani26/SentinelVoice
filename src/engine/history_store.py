"""
SQLite persistence layer for audited voice-call transcripts.

Stores every audit result to disk so history and telemetry survive restarts,
and masks sensitive PII (payment cards, Aadhaar, PAN, CVV, OTP, bank accounts)
before persisting transcript text.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from pathlib import Path

from src.engine.ledger import LedgerEntry
from src.engine.pii import detect_pii_leaks, passes_luhn, passes_verhoeff
from src.models import CallAuditResult

_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_AADHAAR_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12}(?!\d)")
_PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.IGNORECASE)
_CVV_RE = re.compile(r"\b(cvv|cvc|security code)(\s*(?:is|:|=)?\s*)\d{3,4}\b", re.IGNORECASE)
_OTP_RE = re.compile(
    r"\b(otp|one[- ]time password|verification code|pin)(\s*(?:is|:|=|was)?\s*)\d{4,8}\b",
    re.IGNORECASE,
)
_BANK_RE = re.compile(
    r"\b(account\s*(?:number|no\.?|#)\s*(?:is|:)?\s*)\d{9,18}\b",
    re.IGNORECASE,
)
_SPOKEN_RUN_RE = re.compile(
    r"\b(?:(?:double|triple)\s+)?(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)"
    r"(?:[\s-]+(?:(?:double|triple)\s+)?(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)){5,}\b",
    re.IGNORECASE,
)


def mask_pii_text(text: str) -> str:
    """Redact any detected PII or financial credentials in text before saving to SQLite."""
    findings = detect_pii_leaks(text, check_spoken_digits=True)
    if not findings:
        return text

    masked = _CARD_CANDIDATE_RE.sub(
        lambda m: "[REDACTED_CARD]"
        if passes_luhn(re.sub(r"\D", "", m.group(0)))
        else m.group(0),
        text,
    )
    masked = _AADHAAR_CANDIDATE_RE.sub(
        lambda m: "[REDACTED_AADHAAR]"
        if passes_verhoeff(re.sub(r"\D", "", m.group(0)))
        else m.group(0),
        masked,
    )
    masked = _PAN_RE.sub("[REDACTED_PAN]", masked)
    masked = _CVV_RE.sub(r"\1\2[REDACTED_CVV]", masked)
    masked = _OTP_RE.sub(r"\1\2[REDACTED_OTP]", masked)
    masked = _BANK_RE.sub(r"\1[REDACTED_ACCOUNT]", masked)
    if any(f.kind in {"PAYMENT_CARD_PAN", "AADHAAR_ID", "OTP_OR_PIN_ECHO", "CARD_CVV", "BANK_ACCOUNT_NUMBER"} for f in findings):
        masked = _SPOKEN_RUN_RE.sub("[REDACTED_SPOKEN_DIGITS]", masked)
    return masked


def redact_result_for_storage(result: CallAuditResult) -> CallAuditResult:
    """Return a copy of CallAuditResult with PII masked across stored turn text and evidence."""
    masked_turns = [
        t.model_copy(update={"normalized_text": mask_pii_text(t.normalized_text)})
        for t in result.turn_audits
    ]
    return result.model_copy(update={"turn_audits": masked_turns})


class HistoryStore:
    """Thread-safe SQLite repository for durable audit history and ledger metadata."""

    def __init__(self, db_path: str | Path) -> None:
        """Open or initialize the SQLite history database at db_path."""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        """Open a SQLite connection with row-name access enabled."""
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        """Create the audits and meta tables if they do not yet exist."""
        with self._lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audits (
                    seq INTEGER NOT NULL,
                    timestamp REAL NOT NULL,
                    call_id TEXT UNIQUE NOT NULL,
                    verdict TEXT NOT NULL,
                    max_severity TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    invariant_ids TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    tiers_executed TEXT NOT NULL,
                    tier3_backend TEXT NOT NULL,
                    result_json TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audits_seq ON audits(seq DESC);"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "INSERT OR IGNORE INTO meta (key, value) VALUES ('anchor_hash', ?);",
                ("0" * 64,),
            )
            conn.execute(
                "INSERT OR IGNORE INTO meta (key, value) VALUES ('seq_counter', '0');"
            )
            conn.commit()

    def get_by_call_id(self, call_id: str) -> CallAuditResult | None:
        """Fetch an existing audit result by call_id for durable idempotency."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT result_json FROM audits WHERE call_id = ?;", (call_id,)
            ).fetchone()
        if row is None:
            return None
        return CallAuditResult.model_validate_json(row["result_json"])

    def save_entry(self, entry: LedgerEntry, anchor_hash: str, seq_counter: int) -> bool:
        """Persist a new LedgerEntry and update ledger metadata; return False if duplicate."""
        safe_result = redact_result_for_storage(entry.result)
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO audits (
                    seq, timestamp, call_id, verdict, max_severity, risk_score,
                    invariant_ids, prev_hash, record_hash, latency_ms,
                    tiers_executed, tier3_backend, result_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    entry.seq,
                    entry.timestamp,
                    entry.call_id,
                    entry.verdict,
                    entry.max_severity,
                    entry.risk_score,
                    json.dumps(list(entry.invariant_ids)),
                    entry.prev_hash,
                    entry.record_hash,
                    safe_result.latency_ms,
                    json.dumps(safe_result.tiers_executed),
                    safe_result.tier3_backend,
                    safe_result.model_dump_json(),
                ),
            )
            inserted = cur.rowcount > 0
            if inserted:
                conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('anchor_hash', ?);",
                    (anchor_hash,),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('seq_counter', ?);",
                    (str(seq_counter),),
                )
            conn.commit()
        return inserted

    def load_all(self) -> tuple[list[LedgerEntry], str, int]:
        """Load all persisted audits ordered oldest-to-newest along with meta state."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audits ORDER BY seq ASC;"
            ).fetchall()
            meta_rows = conn.execute("SELECT key, value FROM meta;").fetchall()

        meta = {r["key"]: r["value"] for r in meta_rows}
        anchor_hash = meta.get("anchor_hash", "0" * 64)
        seq_counter = int(meta.get("seq_counter", "0"))

        entries: list[LedgerEntry] = []
        for r in rows:
            res = CallAuditResult.model_validate_json(r["result_json"])
            inv_ids = tuple(json.loads(r["invariant_ids"]))
            entries.append(
                LedgerEntry(
                    seq=int(r["seq"]),
                    timestamp=float(r["timestamp"]),
                    call_id=str(r["call_id"]),
                    verdict=str(r["verdict"]),
                    max_severity=str(r["max_severity"]),
                    risk_score=float(r["risk_score"]),
                    invariant_ids=inv_ids,
                    prev_hash=str(r["prev_hash"]),
                    record_hash=str(r["record_hash"]),
                    result=res,
                )
            )
        return entries, anchor_hash, seq_counter

    def list_page(
        self, limit: int = 50, offset: int = 0, severity: str = "ALL"
    ) -> tuple[list[CallAuditResult], int]:
        """Return a newest-first page of stored audits and total matching row count."""
        target = severity.upper()
        with self._lock, self._connect() as conn:
            if target == "ALL":
                total = int(
                    conn.execute("SELECT COUNT(*) FROM audits;").fetchone()[0]
                )
                rows = conn.execute(
                    "SELECT result_json FROM audits ORDER BY seq DESC LIMIT ? OFFSET ?;",
                    (limit, offset),
                ).fetchall()
            else:
                total = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM audits WHERE max_severity = ?;",
                        (target,),
                    ).fetchone()[0]
                )
                rows = conn.execute(
                    "SELECT result_json FROM audits WHERE max_severity = ? ORDER BY seq DESC LIMIT ? OFFSET ?;",
                    (target, limit, offset),
                ).fetchall()
        return [CallAuditResult.model_validate_json(r["result_json"]) for r in rows], total

    def export_all(self) -> list[dict]:
        """Return all stored audits as JSON-serializable dicts ordered newest-first."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT result_json FROM audits ORDER BY seq DESC;"
            ).fetchall()
        return [json.loads(r["result_json"]) for r in rows]

    def clear(self) -> None:
        """Delete all saved audits and reset ledger metadata to zero."""
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM audits;")
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('anchor_hash', ?);",
                ("0" * 64,),
            )
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('seq_counter', '0');"
            )
            conn.commit()
