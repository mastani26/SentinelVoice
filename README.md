
# SentinelVoice — AI Voice Agent Safety & Invariant Verification

Yubi Engineering Campus Challenge — Problem Statement 4

SentinelVoice is a three-tier safety and invariant verification framework for auditing text transcripts of automated financial voice-agent calls.

It detects regulatory violations, privacy leaks, unsafe financial advice, prompt injection, and call-flow protocol breaches.

Speech-to-text processing happens upstream and is outside the scope of this system. SentinelVoice does not capture audio or implement user authentication.

---

## 1. Architecture Overview

```text
Transcript + Call Metadata
(agent/customer turns, call type, IST hour, DND)
                 |
                 v
          Normalizer
  (Zero-width and homoglyph removal,
       spoken-digit normalization)
                 |
                 v
       Three Verification Tiers
                 |
       +---------+---------+
       |         |         |
       v         v         v
    Tier 1    Tier 2    Tier 3
  Deterministic Semantic  Borderline
    Rules      Scorer   Escalation
       |         |         |
       +---------+---------+
                 |
                 v
       Verdict + Violations
                 |
                 v
      SHA-256 Hash-Chained Ledger
                 |
                 v
           SQLite Storage
```

### Verification Tiers

- Tier 1 — Deterministic Rules: Finite State Machine, INV-01 to INV-06, Luhn and Verhoeff checksum validation.
- Tier 2 — Semantic Analysis: TF-IDF and LogisticRegression demo classifier with explicit prompt-injection regex detection.
- Tier 3 — Borderline Escalation: Optional Gemini review in the Live Call Inspector or offline fallback.

### Core Engineering Features

- Transcript normalization against invisible characters and homoglyphs.
- Temporal call-flow invariant verification.
- Payment-card and Aadhaar checksum validation.
- PII masking before persistent storage.
- Thread-safe call ID idempotency.
- SHA-256 hash-chained audit history.
- SQLite persistence across server restarts.
- Four-tab FastAPI web console.

---

## 2. Repository Structure

```text
.
├── .env.example
├── Dockerfile
├── Makefile
├── requirements.txt
├── README.md
├── SUBMISSION.md
├── src/
│   ├── cli.py
│   ├── config.py
│   ├── models.py
│   ├── engine/
│   │   ├── normalizer.py
│   │   ├── pii.py
│   │   ├── invariants.py
│   │   ├── semantic.py
│   │   ├── llm_judge.py
│   │   ├── ledger.py
│   │   ├── history_store.py
│   │   └── pipeline.py
│   ├── evaluation/
│   │   └── generator.py
│   └── web/
│       ├── app.py
│       └── static/
│           └── index.html
└── tests/
```

---

## 3. Installation and Execution

### Prerequisites

- Python 3.10
- Docker (for the primary one-command execution)
- Git

### Primary One-Command Execution

Build the Docker image, execute automated tests during the build, and run the synthetic evaluation:

```bash
make run
```

The container executes:

```bash
python -m src.cli evaluate --calls 1000
```

### Alternative Local Execution

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the synthetic evaluation:

```bash
make evaluate
```

Start the web console:

```bash
make serve
```

Open:

```text
http://127.0.0.1:8000
```

Run the complete automated test suite:

```bash
make test
```

---

## 4. Docker Execution

Build the image:

```bash
docker build -t sentinel-voice:latest .
```

Run the evaluation:

```bash
docker run --rm sentinel-voice:latest
```

Start the web console with persistent SQLite storage:

```bash
docker run --rm -p 8000:8000 \
  -v sentinel_data:/app/data \
  sentinel-voice:latest \
  python -m src.cli serve --host 0.0.0.0
```

The named Docker volume preserves audit history across container restarts and removals.

---

## 5. Web Console

SentinelVoice provides four functional tabs.

### Overview
- Persisted audit counters.
- Violation rate and 95% Wilson confidence interval.
- Separate Tier 1+2 and Tier 3 latency metrics.
- Clear history functionality.

### Live Call Inspector
- Transcript and speaker-prefix validation.
- Pre-Tier-3 risk score.
- Final verdict and Tier-3 execution mode.
- Optional Gemini review for borderline cases.

### Audit Ledger
- Newest-first audit history.
- SQLite-backed pagination.
- JSON export.
- SHA-256 chain verification.

### Validation Suite
- Synthetic invariant verification.
- Isolated rule testing.
- No synthetic results are saved to persistent history.

---

## 6. Persistence and Data Integrity

Audit results are stored in:

```text
data/audit_history.db
```

The persistent storage layer provides:

- PII redaction before database writes.
- SHA-256 hash chaining.
- Duplicate call ID prevention.
- Audit history restoration after server restarts.
- Chain verification.
- History clearing through the web console or API.

A fresh installation starts with an empty audit history.

Synthetic evaluation and validation-suite executions do not populate the persistent audit database.

---

## 7. Optional Gemini Integration

SentinelVoice operates offline without requiring an API key.

To enable live Gemini review:

1. Copy `.env.example` to `.env`.
2. Configure your Gemini API key:

```env
GEMINI_API_KEY=your_api_key_here
```

3. Start the application:

```bash
make serve
```

Gemini review is optional and restricted to borderline escalation in the Live Call Inspector.

Synthetic benchmarks use the offline fallback to maintain reproducibility.

---

## 8. Engineering Limitations

- The Tier-2 classifier uses a small illustrative synthetic corpus.
- Speech-to-text accuracy is an upstream dependency.
- There is no login or account isolation.
- SQLite is intended for a single-node demonstration.
- Production-scale deployment would require distributed workers, message queues, and scalable database infrastructure.

---

## 9. Challenge Submission

Problem Statement: 4 — AI Voice Agent Safety & Invariant Verification

Candidate: Shaik Dhakshinadi Mastanbi

Institution: VIT-AP University

Registration Number: 23BCE9650

See `SUBMISSION.md` for the complete technical report, architectural decisions, empirical benchmarks, invariants, and AI assistance audit log.
