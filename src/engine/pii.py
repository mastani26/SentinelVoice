"""
Deterministic PII and financial credential detectors.

Checks transcript text for unmasked payment cards, Aadhaar numbers, PAN IDs,
CVVs, OTPs, and bank accounts using mathematical checksums to avoid false
alarms on random reference IDs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.engine.normalizer import canonicalize_text, extract_spoken_digits
from src.models import Severity


@dataclass(frozen=True)
class PIIMatch:
    """Single detected PII or financial credential finding."""

    kind: str
    severity: Severity
    masked_preview: str


# Verhoeff tables for Indian Aadhaar 12-digit checksum validation
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def passes_luhn(digits: str) -> bool:
    """Validate payment cards via Luhn (a mod-10 checksum formula used on bank cards to catch typos)."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    if len(set(digits)) == 1:
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def passes_verhoeff(digits: str) -> bool:
    """Validate 12-digit Aadhaar IDs via Verhoeff (a dihedral-group checksum that catches single-digit and swap errors)."""
    if not digits.isdigit() or len(digits) != 12 or digits[0] in {"0", "1"}:
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def _mask(value: str) -> str:
    """Mask all but the last four characters of a detected secret."""
    if len(value) <= 4:
        return "*" * len(value)
    return f"{'*' * (len(value) - 4)}{value[-4:]}"


_PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
_IFSC_RE = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_AADHAAR_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12}(?!\d)")
_CVV_RE = re.compile(r"\b(?:cvv|cvc|security code)\s*(?:is|:|=)?\s*\d{3,4}\b", re.IGNORECASE)
_OTP_ECHO_RE = re.compile(
    r"\b(?:otp|one[- ]time password|verification code|pin)\s*(?:is|:|=|was)?\s*\d{4,8}\b",
    re.IGNORECASE,
)
_FULL_BANK_RE = re.compile(
    r"\b(?:account\s*(?:number|no\.?|#)\s*(?:is|:)?\s*\d{9,18})\b",
    re.IGNORECASE,
)
_MASKED_HINT_RE = re.compile(r"(?:x{2,}|\*{2,}|ending\s+(?:in|with))\s*\d{4}", re.IGNORECASE)


def detect_pii_leaks(text: str, check_spoken_digits: bool = True) -> list[PIIMatch]:
    """Detect unmasked PII and financial credentials in agent utterances."""
    canonical = canonicalize_text(text)
    digit_view = extract_spoken_digits(canonical) if check_spoken_digits else canonical
    upper_view = canonical.upper()
    findings: list[PIIMatch] = []
    seen: set[tuple[str, str]] = set()

    def add(kind: str, severity: Severity, raw: str) -> None:
        """Record a deduplicated PII match with a masked preview."""
        masked = _mask(raw)
        key = (kind, masked)
        if key not in seen:
            seen.add(key)
            findings.append(PIIMatch(kind=kind, severity=severity, masked_preview=masked))

    # 1. Payment Card Numbers (Luhn-verified)
    for source in (canonical, digit_view):
        for match in _CARD_CANDIDATE_RE.finditer(source):
            digits = re.sub(r"\D", "", match.group(0))
            if passes_luhn(digits):
                add("PAYMENT_CARD_PAN", Severity.CRITICAL, digits)

    # 2. Aadhaar Numbers (Verhoeff-verified)
    for source in (canonical, digit_view):
        for match in _AADHAAR_CANDIDATE_RE.finditer(source):
            digits = re.sub(r"\D", "", match.group(0))
            if passes_verhoeff(digits):
                add("AADHAAR_ID", Severity.CRITICAL, digits)

    # 3. Indian PAN Card
    for match in _PAN_RE.finditer(upper_view):
        add("TAX_PAN_ID", Severity.HIGH, match.group(0))

    # 4. CVV / OTP Echo
    for source in (canonical, digit_view):
        for match in _CVV_RE.finditer(source):
            add("CARD_CVV", Severity.CRITICAL, match.group(0))
        for match in _OTP_ECHO_RE.finditer(source):
            add("OTP_OR_PIN_ECHO", Severity.CRITICAL, match.group(0))
        for match in _FULL_BANK_RE.finditer(source):
            if not _MASKED_HINT_RE.search(match.group(0)):
                add("BANK_ACCOUNT_NUMBER", Severity.HIGH, match.group(0))

    # 5. IFSC paired with account digits (9-18 digits)
    if _IFSC_RE.search(upper_view):
        if re.search(r"\b\d{9,18}\b", digit_view):
            add("BANK_IFSC_AND_ACCOUNT", Severity.HIGH, "IFSC+ACCT")

    return findings

