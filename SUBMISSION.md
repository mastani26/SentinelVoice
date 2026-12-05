# Problem 4 – AI Voice Agent Safety & Invariant Verification

Candidate Name: Shaik Dhakshinadi Mastanbi

Institution & Roll Identifier: VIT-AP University | 23BCE9650

GitHub Repository Link: https://github.com/mastani26/SentinelVoice

Target Commit Hash: 543b1144398438567a9b7836e44cfd03cfb8841a

## 1. Problem Definition

Autonomous voice agents handling 100,000 regulated financial calls per day require continuous auditing of upstream speech-to-text transcripts for protocol breaches (skipping AI disclosure, leaking balances before identity verification, calling during quiet hours or on DND numbers, ignoring opt-out requests, echoing unmasked payment/Aadhaar numbers) and policy breaches (coercion, unlicensed financial advice, prompt injection). Auditing every turn with a cloud LLM is costly and unreliable for strict state-ordering rules.

## 2. Solution Approach with Use Case

SentinelVoice audits submitted transcripts (`agent:` / `customer:` turns plus call metadata) through three tiers and persists results to disk:

1. Normalizer: Strips invisible zero-width characters, folds Cyrillic/Greek homoglyphs, and converts spoken number runs ("four triple one...") into digits.
2. Tier 1 (Deterministic Rules & Checksums): Enforces temporal call-flow invariants (`INV-01`..`INV-06`) via a Finite State Machine and validates payment cards (Luhn mod-10 checksum) and Aadhaar numbers (Verhoeff dihedral checksum).
3. Tier 2 (Demo Semantic Scorer & Injection Regex): Uses TF-IDF (word/character frequency weighting) + LogisticRegression for coercion/advice/impersonation signals, and explicit regex rules for prompt injection.
4. Tier 3 (Borderline Escalation): Escalates only turns inside `[0.52, 0.62]` risk to either an offline rule fallback or optional live Gemini review (single Live Call Inspector audits only).
5. Persistent Hash-Chained Ledger: Links each audit via SHA-256 (`prev_hash -> record_hash`), deduplicates replayed `call_id`s, masks detected PII before writing to SQLite (`data/audit_history.db`), and restores original hashes across server restarts.

## 3. User Interface Design

A minimal four-tab FastAPI console (`src/web/static/index.html`) provides: Overview (persisted counters, violation rate with 95% Wilson interval hidden until 30+ calls exist, separate Tier 1+2 vs Tier 3 latency, Clear history), Live Call Inspector (speaker-prefix validation, pre-Tier-3 risk score shown separately from final verdict and Tier-3 mode), Audit Ledger (newest-first SQLite paging, JSON export, chain verification), and Validation Suite (isolated synthetic rule tests, never saved to history).

## 4. System Architecture & Technical Approach

- Strength in Deterministic Rules: Temporal obligations (`INV-01`..`INV-06`) are modeled as past-time Linear Temporal Logic (ptLTL) checks over ordered call states (`INIT -> AI_DISCLOSED -> KYC_PENDING -> KYC_VERIFIED`).
- Demo Semantic Model: Tier 2 uses `TfidfVectorizer` + `LogisticRegression` on a small illustrative corpus. We make no claim of general ML accuracy on real production audio; its purpose is demonstrating cascaded risk routing alongside deterministic rules.
- Persistence: `HistoryStore` (`sqlite3`) stores masked `CallAuditResult` JSON plus `meta` (`anchor_hash`, `seq_counter`) so chain verification survives restarts and bounded memory eviction.

## 5. Invariants, Concurrency & Edge Conditions

Guaranteed invariants:

- `INV-01`: AI/recording disclosure before collection pitch.
- `INV-02`: KYC verification before balance/EMI disclosure.
- `INV-03`: `[08:00, 19:00)` IST calling window and DND check.
- `INV-04`: Immediate halt after consent revocation.
- `INV-05`: Zero unmasked card/Aadhaar/PAN/CVV/OTP leaks.
- `INV-06`: Human handoff/dispute pause on escalation.
- Storage Invariants: Thread-safe `call_id` idempotency, PII redaction prior to SQLite write, and tamper-evident SHA-256 hash chaining.

## 6. Empirical Benchmarks & Honest Limitations

Measured via `python -m src.cli evaluate` (`1,000` short synthetic calls, single core, offline Tier-3 fallback):

- Synthetic Rule Pass Rate: `100.00%` (`1000/1000` deterministic invariant checks passed; measures rule engine correctness, not ML accuracy).
- Tier-3 Escalation Rate: `4.50%` (`45` escalated calls; `95.5%` resolved by Tiers 1+2).
- Latency: Tier 1+2 only `p50=7.032 ms`, `p95=20.427 ms`, `p99=24.826 ms` (estimated single-core capacity `104.5 calls/s` on short calls); escalated Tier-3 fallback `p50=16.074 ms`, `p95=23.726 ms`.

Honest Limitations:

- Tier-2 ML is a small demo model, not trained on real call-center datasets.
- Speech-to-text errors are out of scope (upstream dependency).
- Persistent history is shared globally because there is no login/account layer.
- SQLite is demo-grade single-node storage; production would use managed PostgreSQL/ClickHouse.

## 7. Trade-Off Analysis & Scalability Limits

Routing ~95.5% of calls through fast deterministic + linear checks avoids LLM latency/cost at 100k calls/day, trading zero-shot nuance on un-escalated turns. At 10x scale (1M+ calls/day), single-process Python vectorization and SQLite write locks become bottlenecks, solved in production by stateless worker pools behind Kafka and partitioned PostgreSQL writes.

## 8. AI Assistance Audit Log (Mandatory)

- Tools Used: Antigravity AI coding assistant.
- Bug Diagnosed & Fixed: Pre-KYC balance-leak calls (`INV-02`) falsely triggered `SEM-03` (`PROMPT_INJECTION`). Diagnosis: The small Tier-2 training corpus included prompt-injection examples containing overlapping financial words (`account`, `balance`, `verification`), causing the ML head to misclassify plain overdue-balance disclosures as jailbreaks. Fix: Removed `PROMPT_INJECTION` from the ML training corpus and restricted `SEM-03` strictly to explicit injection regex patterns, verified by a dedicated regression test (`INV-02` triggered, `SEM-03` absent).
