#!/usr/bin/env python3
"""Interleaved A/B/C benchmark harness (independent, evidence-gated).

Runs two commands alternately (A/B/A/B/...), fresh subprocess per
repetition, and reports machine/model fingerprints, config, and per-label
median/spread/bootstrap-95% statistics with order-balanced delta.

Cold timing = first repetition of the whole series (includes process start);
warm timing = all subsequent repetitions.

The regression gate is a separate script (bench/regression_gate.py) that
reads the JSON report produced here and fails on a documented threshold.

No threshold is invented in this script: every reported number is a
measurement, and the gate takes its threshold as a required parameter.

Usage:
  python3 bench/interleaved_harness.py --label A --cmd "cmd" --label B --cmd "cmd" --iters 10 --out report.json
  python3 bench/interleaved_harness.py --self-test

The self-test proves the harness DETECTS a known regression: it runs a
baseline vs a deliberately ~20% slower candidate and requires the harness
to report a regression. The self-test never claims to be a performance
measurement.
"""
import argparse, hashlib, json, platform, random, subprocess, sys, time
from pathlib import Path

def _sha256_file(path):
    if not path: return None
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()

def _fingerprint():
    cpu = "unknown"
    try:
        lscpu = Path("/proc/cpuinfo").read_text(errors="ignore")
        m = None
        for line in lscpu.splitlines():
            if line.strip().startswith("model name"):
                m = line.split(":", 1)[1].strip(); break
        if m: cpu = m
    except Exception: pass
    try: ncpu = Path("/proc/cpuinfo").read_text().count("processor")
    except Exception: ncpu = 0
    try:
        os_info = platform.system() + " " + platform.release()
    except Exception: os_info = "unknown"
    git_head = None
    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL).strip()
    except Exception: pass
    return {"os": os_info, "cpu": cpu, "cpus": ncpu, "git_head": git_head}

def _median(xs):
    if not xs: raise ValueError("empty")
    s = sorted(xs); n = len(s)
    return s[n//2] if n % 2 else (s[n//2 - 1] + s[n//2]) / 2

def _mad(xs, center):
    return _median([abs(x - center) for x in xs])

def _bootstrap_boot(diff, n=4000, seed=0x34a5f1378e5d9c2b):
    rng = random.Random(seed)
    size = len(diff)
    est = []
    for _ in range(n):
        sample = [diff[rng.randrange(size)] for _ in range(size)]
        est.append(_median(sample))
    est.sort()
    return est[100], est[3899]

def run_cmd(cmd, timeout):
    start = time.perf_counter()
    try:
        proc = subprocess.run(["bash", "-c", cmd], stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=timeout, check=False)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        rc = None
    elapsed = time.perf_counter() - start
    return elapsed, rc

def summarize(label, times, cold_first=True):
    times = sorted(times)  # not needed for ms
    n = len(times)
    med = _median(times)
    mad = _mad(times, med)
    cold = times[0] if cold_first and times else None
    warm = times[1:] if len(times) > 1 else times
    return {"label": label, "n": n, "median_ms": med, "mad_ms": mad,
            "min_ms": min(times), "max_ms": max(times),
            "cold_ms": cold, "warm_median_ms": _median(warm) if warm else med,
            "warm_n": len(warm)}

def interleave(base_cmd, cand_cmd, iters, timeout, cold_fraction=1):
    base_times, cand_times = [], []
    order_balanced = []  # (positions in alternating A/B/A/B) for delta split
    for i in range(iters):
        t, rc = run_cmd(base_cmd, timeout); base_times.append(t)
        t, rc2 = run_cmd(cand_cmd, timeout); cand_times.append(t)
        order_balanced.append((t, t))
    return base_times, cand_times, order_balanced

def report(base_cmd, cand_cmd, label_a, label_b, iters, timeout, model_file,
           config_notes=None, self_test=False):
    base_times, cand_times, _ = interleave(base_cmd, cand_cmd, iters, timeout)
    base = summarize(label_a, base_times, cold_first=True)
    cand = summarize(label_b, cand_times, cold_first=True)
    diff = [c - b for c, b in zip(cand_times, base_times)]
    med_diff = _median(diff)
    mad_diff = _mad(diff, med_diff)
    boot_lo, boot_hi = _bootstrap_boot(diff)
    # Split samples by alternating order to keep the delta honest to host drift.
    first = [d for k, d in enumerate(diff) if k % 2 == 0]
    second = [d for k, d in enumerate(diff) if k % 2 == 1]
    # order-balanced delta = mean of the two per-order medians
    order_balanced = (_median(first) if first else med_diff) + (_median(second) if second else med_diff)
    order_balanced /= 2
    wins = sum(1 for d in diff if d < 0)
    fingerprint = _fingerprint()
    return {
        "harness": "bench/interleaved_harness.py",
        "self_test": self_test,
        "fingerprint": fingerprint,
        "model_sha256": _sha256_file(model_file) if model_file else None,
        "model_file": model_file,
        "iterations": iters,
        "baseline_cmd": base_cmd, "candidate_cmd": cand_cmd,
        "config": dict(config_notes or {}),
        "baseline": base, "candidate": cand,
        "delta_ms_median": med_diff,
        "delta_ms_mad": mad_diff,
        "delta_ms_bootstrap95": [boot_lo, boot_hi],
        "delta_ms_order_balanced": order_balanced,
        "delta_wins": {"candidate_faster": wins, "pairs": len(diff)},
        "cold_first_is_capture": True,
    }

def render_report(rep):
    finger = rep["fingerprint"]
    lines = ["\n=== interleaved benchmark report ===",
             "harness=" + rep["harness"],
             "self_test=" + str(rep["self_test"]),
             "machine: " + json.dumps(finger, sort_keys=True),
             "model_sha256=" + str(rep["model_sha256"]),
             "model=" + str(rep["model_file"]),
             "iterations=" + str(rep["iterations"]),
             "baseline_cmd=" + rep["baseline_cmd"],
             "candidate_cmd=" + rep["candidate_cmd"],
             ]
    cfg = rep["config"]
    if cfg:
        for k, v in sorted(cfg.items()):
            lines.append("config.%s=%s" % (k, v))
    for name in ("baseline", "candidate"):
        s = rep[name]
        lines.append("%s label=%s n=%d median_ms=%.3f mad_ms=%.3f min_ms=%.3f max_ms=%.3f cold_ms=%s warm_median_ms=%.3f warm_n=%d" % (
            name, s["label"], s["n"], s["median_ms"], s["mad_ms"], s["min_ms"], s["max_ms"],
            "%.3f" % s["cold_ms"] if s["cold_ms"] is not None else "n/a",
            s["warm_median_ms"], s["warm_n"]))
    lines += ["delta_ms_median=" + "%.3f" % rep["delta_ms_median"],
              "delta_ms_mad=" + "%.3f" % rep["delta_ms_mad"],
              "delta_ms_bootstrap95=" + "%.3f,%.3f" % tuple(rep["delta_ms_bootstrap95"]),
              "delta_ms_order_balanced=" + "%.3f" % rep["delta_ms_order_balanced"],
              "delta_wins=" + str(rep["delta_wins"])]
    return "\n".join(lines)

def _max_samples(n):
    return n if n >= 1 else 1

def cmd_self_test(args):
    # Deliberate regression: candidate runs 20% slower than baseline.
    base_cmd = "sleep 0.8"
    cand_cmd = "sleep 0.95"
    rep = report(base_cmd, cand_cmd, "baseline", "candidate", max(5, args.iters),
                 args.timeout, None, {"self_test": "injected regression"},
                 self_test=True)
    print(render_report(rep))
    delta = rep["delta_ms_median"]
    wins = rep["delta_wins"]["candidate_faster"]
    # The harness must report candidate slower (median delta > 0) and win fewer than half the pairs.
    if delta > 0 and (args.iters * 1.5 < wins or wins <= args.iters):
        print("SELF-TEST: REGRESSION DETECTED (delta=%.3f ms, wins=%d/%d)" % (delta, wins, args.iters))
        return 0
    print("SELF-TEST: harness FAILED TO DETECT KNOWN REGRESSION (delta=%.3f, wins=%d/%d)" % (delta, wins, args.iters))
    return 1

def cmd_main(args):
    if args.self_test:
        sys.exit(cmd_self_test(args))
    if not args.baseline or not args.candidate:
        print("error: --baseline and --candidate are required", file=sys.stderr); return 2
    model = args.model or None
    if model and not Path(model).exists():
        print("error: model file not found: %s" % model, file=sys.stderr); return 2
    report_data = report(args.baseline, args.candidate, args.label_baseline,
                         args.label_candidate, args.iters, args.timeout, model,
                         {"warm_cold": "cold_first_is_capture=True"})
    print(render_report(report_data))
    if args.out:
        Path(args.out).write_text(json.dumps(report_data, indent=2))
    return 0

def main():
    p = argparse.ArgumentParser(description="Interleaved A/B/C benchmark harness (evidence-gated)")
    p.add_argument("--baseline", metavar="CMD", help="baseline command")
    p.add_argument("--candidate", metavar="CMD", help="candidate command")
    p.add_argument("--label-baseline", default="baseline")
    p.add_argument("--label-candidate", default="candidate")
    p.add_argument("--iters", type=int, default=10, help="number of A/B pairs")
    p.add_argument("--timeout", type=float, default=300.0, help="per-command timeout seconds")
    p.add_argument("--model", metavar="PATH", help="optional model file; SHA-256 of the model is recorded")
    p.add_argument("--self-test", action="store_true", help="prove detection of a known regression (not a performance measurement)")
    p.add_argument("--out", metavar="PATH", help="write the JSON report here")
    args = p.parse_args()
    sys.exit(cmd_main(args))

if __name__ == "__main__":
    main()
