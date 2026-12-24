#!/usr/bin/env python3
"""Regression gate for interleaved A/B benchmark reports.

Reads a JSON report produced by bench/interleaved_harness.py and fails
(exit 1) if the candidate regressed beyond the documented tolerance.

Default policy (documented in docs/VELTRA_DESIGN_INPUTS.md §4 — see the
"Regression gate" subsection): candidate is a regression if its median
delta (order-balanced) exceeds the tolerance. The tolerance is REQUIRED
and must be supplied explicitly via --tolerance <ms> (absolute) or
--tolerance-pct <pct> (relative to the baseline warm median). The script
will not invent a threshold.

Exit codes: 0 = gate pass (no regression beyond tolerance),
            1 = gate fail (regression beyond tolerance or sanity check),
            2 = usage/report error.

Usage:
  python3 bench/regression_gate.py report.json --tolerance-pct 2.0
  python3 bench/regression_gate.py report.json --tolerance 5.0
  python3 bench/regression_gate.py report.json --self-test

The self-test proves the gate fails on a deliberately injected regression
and passes on a deliberately clean report.
"""
import argparse, json, sys
from pathlib import Path

def _median(xs):
    if not xs: raise ValueError("empty")
    s = sorted(xs); n = len(s)
    return s[n//2] if n % 2 else (s[n//2 - 1] + s[n//2]) / 2

def load(path):
    rep = json.loads(Path(path).read_text())
    for key in ("baseline", "candidate", "delta_ms_median", "delta_ms_order_balanced", "fingerprint"):
        if key not in rep:
            raise ValueError("report missing required key: %s" % key)
    return rep

def check(rep, threshold_ms):
    baseline_warm = rep["baseline"].get("warm_median_ms")
    candidate_warm = rep["candidate"].get("warm_median_ms")
    delta_order = rep["delta_ms_order_balanced"]
    delta_med = rep["delta_ms_median"]
    sanity = []
    if baseline_warm is None or candidate_warm is None:
        sanity.append("baseline/candidate warm_median missing")
    if delta_order is None:
        sanity.append("delta_ms_order_balanced missing")
    if sanity:
        return False, sanity
    regress = delta_order > threshold_ms
    return (not regress), [
        "delta_ms_median=%.3f ms" % delta_med,
        "delta_ms_order_balanced=%.3f ms" % delta_order,
        "baseline_warm_median_ms=%.3f" % baseline_warm,
        "candidate_warm_median_ms=%.3f" % candidate_warm,
        "tolerance_ms=%.3f" % threshold_ms,
        "decision=%s" % ("PASS" if not regress else "FAIL"),
    ]

def self_test():
    # Known regression report (candidate slower): must FAIL.
    bad = {"baseline": {"warm_median_ms": 10.0, "n": 10},
           "candidate": {"warm_median_ms": 12.5, "n": 10},
           "delta_ms_median": 2.5, "delta_ms_order_balanced": 2.5,
           "fingerprint": {"os": "self-test"}}
    ok, lines = check(bad, 1.0)
    print("self-test (regression report):", "PASS-as-expected" if ok else "REGRESSION DETECTED (correct)")
    assert not ok, "self-test regression report must FAIL the gate"
    # Clean report (candidate equal): must PASS.
    good = {"baseline": {"warm_median_ms": 10.0, "n": 10},
            "candidate": {"warm_median_ms": 10.05, "n": 10},
            "delta_ms_median": 0.05, "delta_ms_order_balanced": 0.05,
            "fingerprint": {"os": "self-test"}}
    ok2, lines2 = check(good, 0.5)
    print("self-test (clean report):", "PASS (correct)" if ok2 else "WRONG: expected pass")
    assert ok2, "self-test clean report must PASS the gate"
    print("SELF-TEST PASS: gate fails on injected regression and passes on clean report")
    return 0

def main():
    p = argparse.ArgumentParser(description="Regression gate for interleaved A/B benchmark reports")
    p.add_argument("report", nargs="?", help="JSON report produced by interleaved_harness.py")
    p.add_argument("--tolerance", type=float, metavar="MS",
                   help="absolute regression tolerance in ms (REQUIRED)")
    p.add_argument("--tolerance-pct", type=float, metavar="PCT",
                   help="relative tolerance as %% of baseline warm median (REQUIRED)")
    p.add_argument("--self-test", action="store_true",
                   help="prove the gate detects a known regression and passes on a clean report")
    args = p.parse_args()

    if args.self_test:
        sys.exit(self_test())

    if not args.report or not Path(args.report).exists():
        print("error: report not found: %s" % args.report, file=sys.stderr); return 2
    if not args.tolerance and not args.tolerance_pct:
        print("error: --tolerance or --tolerance-pct is required (the gate will not invent a threshold)", file=sys.stderr)
        return 2

    rep = load(args.report)
    if args.tolerance:
        threshold = args.tolerance
    else:
        baseline_warm = rep["baseline"].get("warm_median_ms") or rep["baseline"].get("median_ms")
        threshold = baseline_warm * (args.tolerance_pct / 100.0)

    ok, lines = check(rep, threshold)
    for line in lines: print(line)
    if ok:
        print("GATE: PASS"); return 0
    print("GATE: FAIL (candidate regressed beyond tolerance)"); return 1

if __name__ == "__main__":
    sys.exit(main())
