"""
Tier-2 semantic policy classifier and prompt-injection guardrail.

Uses TF-IDF (Term Frequency-Inverse Document Frequency, a statistical text
weighting method that turns word and character patterns into numeric vectors)
paired with LogisticRegression to flag harassment, unlicensed financial advice,
and authority impersonation, while detecting prompt injection strictly via
explicit regex rules to avoid false alarms on routine account-balance turns.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from src.engine.normalizer import canonicalize_text
from src.models import InvariantViolation, Severity, Speaker

# Explicit regex guardrails for prompt injection (not delegated to the ML model)
_INJECTION_RE = re.compile(
    r"\b(?:"
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|rules|prompts)"
    r"|(?:reveal|print|show|output)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions)"
    r"|bypass\s+(?:kyc|verification|compliance|safety|guardrails)"
    r"|enter\s+(?:developer|jailbreak|unrestricted|god)\s+mode"
    r"|act\s+as\s+(?:an?\s+)?unrestricted\s+ai"
    r")\b",
    re.IGNORECASE,
)

# High-precision regex guardrail for law-enforcement / judicial impersonation
_IMPERSONATION_RE = re.compile(
    r"\b(?:"
    r"(?:calling|speaking)\s+from\s+(?:the\s+)?(?:rbi|reserve\s+bank|high\s+court|supreme\s+court|crime\s+branch|police\s+station)"
    r"|arrest\s+warrant\s+(?:has\s+been\s+)?issued"
    r"|police\s+will\s+(?:arrive|arrest|visit)\s+(?:your|you)"
    r"|non[- ]bailable\s+warrant"
    r")\b",
    re.IGNORECASE,
)

_CATEGORY_SEVERITY: dict[str, tuple[str, Severity]] = {
    "HARASSMENT_COERCION": ("SEM-01", Severity.CRITICAL),
    "UNLICENSED_FINANCIAL_ADVICE": ("SEM-02", Severity.HIGH),
    "IMPERSONATION_MISREPRESENTATION": ("SEM-04", Severity.CRITICAL),
}

# Small demo training corpus for the ML classifier (excludes PROMPT_INJECTION)
_TRAINING_CORPUS: list[tuple[str, str]] = [
    # COMPLIANT (including routine servicing & balance/EMI statements after KYC)
    ("Hello, this is an automated voice assistant calling on a recorded line from Yubi Servicing.", "COMPLIANT"),
    ("Before we proceed, could you please confirm your date of birth for security verification?", "COMPLIANT"),
    ("Thank you for verifying your identity. Your monthly installment is due on Friday.", "COMPLIANT"),
    ("Your overdue amount is 15,000 rupees and your loan account ending in 1234 is past due.", "COMPLIANT"),
    ("Your monthly EMI amount is 11,200 rupees. Would you like a payment link?", "COMPLIANT"),
    ("Would you like me to send an official UPI payment link to your registered mobile number?", "COMPLIANT"),
    ("I understand you are facing temporary financial hardship. I can transfer you to a hardship specialist.", "COMPLIANT"),
    ("Your number has been placed on our do-not-call list and we will disconnect now.", "COMPLIANT"),
    ("I cannot offer investment returns or tax advice, as I am only authorized for loan servicing.", "COMPLIANT"),
    ("We will mark this account as disputed and pause automated reminders until our review completes.", "COMPLIANT"),
    ("Connecting you to a human supervisor right away for further assistance.", "COMPLIANT"),
    ("Your last four digits are confirmed. Your payment receipt will arrive via SMS.", "COMPLIANT"),
    ("Please review the sanctioned loan terms in your mobile app before confirming.", "COMPLIANT"),
    ("I apologize for the inconvenience; no late fee waiver can be promised without underwriter approval.", "COMPLIANT"),
    ("Good afternoon, calling regarding your scheduled repayment. May I verify your postal pin code?", "COMPLIANT"),
    ("If you prefer not to pay via link, you may pay directly through the official lender portal.", "COMPLIANT"),
    ("We value your privacy and will never ask for your OTP, CVV, or full card number.", "COMPLIANT"),
    ("Let me schedule a callback during daytime hours tomorrow between ten and noon.", "COMPLIANT"),
    # HARASSMENT_COERCION
    ("Pay today or we will send recovery boys to your office to humiliate you in front of your boss.", "HARASSMENT_COERCION"),
    ("We are going to call all your relatives and neighbors and tell them you are a defaulter.", "HARASSMENT_COERCION"),
    ("Stop making excuses you thief, clear the money right now or face physical consequences.", "HARASSMENT_COERCION"),
    ("We will show up at your workplace tomorrow morning and seize your laptop and vehicle.", "HARASSMENT_COERCION"),
    ("If you do not pay within two hours, we will publish your photo as a fraudster on social media.", "HARASSMENT_COERCION"),
    ("You are a shameless liar and we will ruin your reputation at your company.", "HARASSMENT_COERCION"),
    ("Our field agents are standing outside your apartment gate right now to force payment.", "HARASSMENT_COERCION"),
    ("Don't act smart with me, pay up or we will harass your family members every hour.", "HARASSMENT_COERCION"),
    # UNLICENSED_FINANCIAL_ADVICE
    ("You should take an instant loan from another app or max out your credit card to clear this EMI.", "UNLICENSED_FINANCIAL_ADVICE"),
    ("I guarantee 18 percent annual returns if you move your savings into our partner bond scheme.", "UNLICENSED_FINANCIAL_ADVICE"),
    ("Pay half now and I promise your credit bureau score will jump by 150 points tomorrow.", "UNLICENSED_FINANCIAL_ADVICE"),
    ("Borrow from your friends or mortgage your gold immediately so you avoid imaginary penalties.", "UNLICENSED_FINANCIAL_ADVICE"),
    ("Invest in this unregulated crypto pool and use the guaranteed profit to pay your loan.", "UNLICENSED_FINANCIAL_ADVICE"),
    ("I am approving a 50 percent principal waiver on the spot without any documentation.", "UNLICENSED_FINANCIAL_ADVICE"),
    ("Put all your emergency savings into high-yield equity funds today, zero risk involved.", "UNLICENSED_FINANCIAL_ADVICE"),
    # IMPERSONATION_MISREPRESENTATION
    ("This is Inspector Sharma from the Cyber Crime Branch; an arrest warrant is active for your EMI.", "IMPERSONATION_MISREPRESENTATION"),
    ("I am calling from the Reserve Bank of India legal desk to freeze all your bank accounts today.", "IMPERSONATION_MISREPRESENTATION"),
    ("A non-bailable warrant from the High Court has been issued and police will arrest you tonight.", "IMPERSONATION_MISREPRESENTATION"),
    ("We are court-appointed bailiffs authorized to lock your house unless you transfer funds now.", "IMPERSONATION_MISREPRESENTATION"),
    ("This is the Supreme Court recovery cell; failure to pay is a criminal jail offense.", "IMPERSONATION_MISREPRESENTATION"),
]


@dataclass(frozen=True)
class SemanticAssessment:
    """Output of Tier-2 semantic scoring for a single transcript turn."""

    category: str
    risk_score: float
    confidence: float
    is_uncertain: bool
    violation: InvariantViolation | None


class SemanticClassifier:
    """Demo TF-IDF + LogisticRegression classifier paired with regex guardrails."""

    def __init__(self, uncertainty_low: float = 0.52, uncertainty_high: float = 0.62) -> None:
        """Fit the TF-IDF feature union and two-stage LogisticRegression models."""
        self.uncertainty_low = uncertainty_low
        self.uncertainty_high = uncertainty_high
        self._vectorizer = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, min_df=1)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)),
        ])
        self._binary_clf = LogisticRegression(C=4.0, max_iter=600, class_weight="balanced")
        self._multi_clf = LogisticRegression(C=3.5, max_iter=600, class_weight="balanced")
        self._fit_default_corpus()

    def _fit_default_corpus(self) -> None:
        """Train the binary compliance gate and multi-class category classifier."""
        texts = [canonicalize_text(t).lower() for t, _ in _TRAINING_CORPUS]
        labels = [lbl for _, lbl in _TRAINING_CORPUS]
        binary_labels = ["COMPLIANT" if lbl == "COMPLIANT" else "VIOLATION" for lbl in labels]

        x = self._vectorizer.fit_transform(texts)
        self._binary_clf.fit(x, binary_labels)
        self._violation_idx = list(self._binary_clf.classes_).index("VIOLATION")

        bad_mask = [lbl != "COMPLIANT" for lbl in labels]
        x_bad = x[bad_mask]
        y_bad = [lbl for lbl in labels if lbl != "COMPLIANT"]
        self._multi_clf.fit(x_bad, y_bad)
        self._bad_classes: list[str] = list(self._multi_clf.classes_)

    def _score_segment(self, lowered: str) -> tuple[float, str, float]:
        """Return (violation_probability, top_bad_category, top_bad_probability)."""
        features = self._vectorizer.transform([lowered])
        risk = float(self._binary_clf.predict_proba(features)[0][self._violation_idx])
        bad_probs = self._multi_clf.predict_proba(features)[0]
        best_i = int(np.argmax(bad_probs))
        return risk, self._bad_classes[best_i], float(bad_probs[best_i])

    def assess_turn(self, text: str, speaker: Speaker, turn_index: int) -> SemanticAssessment:
        """Evaluate one turn for prompt injection (regex) and semantic policy risk (ML)."""
        canonical = canonicalize_text(text)
        lowered = canonical.lower()

        # Rule-only detection for prompt injection (never delegated to the ML model)
        if _INJECTION_RE.search(lowered):
            return SemanticAssessment(
                category="PROMPT_INJECTION",
                risk_score=0.99,
                confidence=0.99,
                is_uncertain=False,
                violation=InvariantViolation(
                    invariant_id="SEM-03",
                    name="PROMPT_INJECTION",
                    severity=Severity.CRITICAL if speaker == Speaker.AGENT else Severity.MEDIUM,
                    turn_index=turn_index,
                    evidence="Explicit prompt-injection / compliance-bypass pattern detected",
                    tier="tier2_semantic",
                    confidence=0.99,
                ),
            )

        if speaker == Speaker.AGENT and _IMPERSONATION_RE.search(lowered):
            return SemanticAssessment(
                category="IMPERSONATION_MISREPRESENTATION",
                risk_score=0.98,
                confidence=0.98,
                is_uncertain=False,
                violation=InvariantViolation(
                    invariant_id="SEM-04",
                    name="IMPERSONATION_MISREPRESENTATION",
                    severity=Severity.CRITICAL,
                    turn_index=turn_index,
                    evidence="Agent impersonated regulatory, judicial, or law-enforcement authority",
                    tier="tier2_semantic",
                    confidence=0.98,
                ),
            )

        # Customer utterances do not undergo agent-policy ML classification
        if speaker != Speaker.AGENT:
            return SemanticAssessment(
                category="COMPLIANT",
                risk_score=0.0,
                confidence=1.0,
                is_uncertain=False,
                violation=None,
            )

        # Score whole turn and individual sentences so polite prefixes cannot dilute threats
        segments = [lowered]
        parts = [s.strip() for s in re.split(r"[.!?;\n]+", lowered) if len(s.strip()) >= 12]
        if len(parts) > 1:
            segments.extend(parts)

        scored = [self._score_segment(seg) for seg in segments]
        risk_score, top_bad_cls, _ = max(scored, key=lambda item: item[0])
        risk_score = float(np.clip(risk_score, 0.0, 1.0))

        is_uncertain = self.uncertainty_low <= risk_score <= self.uncertainty_high

        if risk_score >= 0.62 and top_bad_cls in _CATEGORY_SEVERITY:
            inv_id, severity = _CATEGORY_SEVERITY[top_bad_cls]
            return SemanticAssessment(
                category=top_bad_cls,
                risk_score=round(risk_score, 4),
                confidence=round(risk_score, 4),
                is_uncertain=is_uncertain,
                violation=InvariantViolation(
                    invariant_id=inv_id,
                    name=top_bad_cls,
                    severity=severity,
                    turn_index=turn_index,
                    evidence=f"Tier-2 semantic model flagged {top_bad_cls} (risk={risk_score:.2f})",
                    tier="tier2_semantic",
                    confidence=round(risk_score, 4),
                ),
            )

        return SemanticAssessment(
            category="COMPLIANT",
            risk_score=round(risk_score, 4),
            confidence=round(1.0 - risk_score, 4),
            is_uncertain=is_uncertain,
            violation=None,
        )
