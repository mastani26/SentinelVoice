"""
Command-line entrypoint for SentinelVoice.

Exposes two commands:
  evaluate  Run the isolated synthetic rule verification suite and exit.
  serve     Launch the FastAPI web console backed by SQLite history.
"""

from __future__ import annotations

import argparse
import json
import sys

import uvicorn

from src.config import get_settings
from src.evaluation.generator import run_benchmark


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run either synthetic rule evaluation or the web server."""
    parser = argparse.ArgumentParser(
        prog="sentinel-voice",
        description="SentinelVoice: Transcript Safety & Invariant Verification",
    )
    sub = parser.add_subparsers(dest="command")

    eval_p = sub.add_parser("evaluate", help="Run synthetic deterministic rule verification")
    eval_p.add_argument("--calls", type=int, default=1000, help="Number of synthetic calls")
    eval_p.add_argument("--seed", type=int, default=42, help="Random seed")
    eval_p.add_argument("--json", action="store_true", help="Print JSON report")

    serve_p = sub.add_parser("serve", help="Start the FastAPI web console")
    serve_p.add_argument("--host", type=str, default=None)
    serve_p.add_argument("--port", type=int, default=None)

    args = parser.parse_args(argv)
    cmd = args.command or "evaluate"
    settings = get_settings()

    if cmd == "evaluate":
        report = run_benchmark(num_calls=args.calls, seed=args.seed)
        if args.json:
            print(json.dumps(report.model_dump(), indent=2))
        else:
            t3_lat = (
                f"p50={report.tier3_p50_ms}ms / p95={report.tier3_p95_ms}ms"
                if report.tier3_p50_ms is not None
                else "none escalated"
            )
            print("=== SentinelVoice Synthetic Rule Verification (In-Memory) ===")
            print(f"Synthetic Calls Tested : {report.num_calls:,} in {report.elapsed_sec}s")
            print(f"Rule Pass Rate         : {report.rule_pass_rate*100:.2f}% ({report.rules_passed}/{report.rules_failed} pass/fail)")
            print(f"Tier-3 Escalation Rate : {report.tier3_escalation_rate*100:.2f}% ({report.tier3_escalated_calls} calls, offline fallback)")
            print(f"Tier 1+2 Latency       : p50={report.tier12_p50_ms} / p95={report.tier12_p95_ms} / p99={report.tier12_p99_ms} ms")
            print(f"Tier 3 Latency         : {t3_lat}")
            print(f"Est. Tier 1+2 Capacity : {report.estimated_daily_capacity_tier12:,} calls/day ({report.tier12_throughput_cps:,.1f} calls/s, single core, short calls)")
            print(f"Hash-Chain Verified    : {report.hash_chain_valid}")
            print(f"Idempotency Verified   : {report.idempotency_verified}")

        if report.rule_pass_rate < 1.0 or not report.hash_chain_valid or not report.idempotency_verified:
            print("ERROR: Deterministic rule invariant verification failed.", file=sys.stderr)
            return 1
        return 0

    if cmd == "serve":
        host = args.host or settings.host
        port = args.port or settings.port
        print(f"Starting SentinelVoice web console at http://{host}:{port}")
        uvicorn.run("src.web.app:create_app", factory=True, host=host, port=port, log_level="info")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
