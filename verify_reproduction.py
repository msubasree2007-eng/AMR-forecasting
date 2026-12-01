#!/usr/bin/env python3
"""
verify_reproduction.py - print the archived / re-computed numbers next to the numbers reported in the manuscript.

It NEVER runs the locked test (step6 --final) and never loads 2022+ data from the raw ECDC file.

Levels
  python verify_reproduction.py
      A. code hashes, B. re-scores the SAVED forecasts in results/ (seconds, no raw data needed).
  python verify_reproduction.py --rerun-validation PATH/TO/ECDC_surveillance_data_Antimicrobial_resistance__1_.csv
      adds C: re-runs step3b and step6 --dry-run (validation years 2019-2021 only) in a temporary copy of the
      scripts and compares the printed tables with the archived logs (about as long as the original runs).
  add  --esac PATH/TO/ESAC_Net_consumption_clean_v2.csv  to also re-run step4 (H4) and compare.
Exit code 0 = every check passed.
"""
import os, sys, re, hashlib, shutil, subprocess, tempfile, argparse
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
SCR = os.path.join(ROOT, "analysis and forecasting scripts"); RES = os.path.join(ROOT, "results")
sys.path.insert(0, SCR); import amr_core as core   # the archived code itself does the scoring

rows = []   # (section, what, reported, recomputed, tol)
def check(sec, what, reported, got, tol): rows.append((sec, what, reported, got, tol))
def sha12(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]

# ---------------------------------------------------------------- A. code integrity
HASH = {"amr_core.py": "229157d37b43", "step6_locked_test.py": "5ebb38e44084"}
marker = open(os.path.join(RES, "LOCKED_TEST_DONE.txt")).read()
for f, h in HASH.items():
    got = sha12(os.path.join(SCR, f)); check("A hash", f"{f} sha256[:12]", h, got, None)
    check("A hash", f"{f} named in LOCKED_TEST_DONE.txt", True, h in marker, None)

# ---------------------------------------------------------------- B. saved forecasts -> reported numbers
PAPER = {  # manuscript values, horizons >= 3, macro MAE ratio to persistence
 "locked":  {"drift": 1.420, "damped": 1.166, "ses": 1.005, "EN": 1.097, "GB": 1.024},
 "dryrun":  {"drift": 1.526, "damped": 1.236, "ses": 0.991, "EN": 1.121, "GB": 1.083}}
IV = {  # coverage, mean interval score, coverage in the >30% resistance group; method -> alpha
 "locked": {"cov": {("C_learned", .1): .899, ("C_learned", .2): .799, ("A_unscaled", .1): .893, ("A_unscaled", .2): .793},
            "isr": {.1: .759, .2: .805}, "hi": {("A_unscaled", .1): .759, ("C_learned", .1): .865, ("A_unscaled", .2): .593, ("C_learned", .2): .726}},
 "dryrun": {"cov": {("C_learned", .1): .880, ("C_learned", .2): .772},
            "isr": {.1: .788, .2: .841}, "hi": {}}}
for tag, label in (("locked", "locked test 2022-2024"), ("dryrun", "validation 2019-2021")):
    V = pd.read_csv(os.path.join(RES, f"{tag}_point_forecasts.csv")); H3 = V[V.h >= 3]
    combos = [c for c, k in H3.groupby("combo").size().items() if k >= core.MIN_ROWS]
    check("B " + tag, f"{label}: combinations in metric", 25, len(combos), 0)
    for m, v in PAPER[tag].items():
        check("B " + tag, f"{label}: {m} macro ratio, h>=3", v, core.macro_rel(H3, m, "persist", combos), 0.0015)
    if tag == "locked":
        lo, hi = core.boot(H3, "GB", "persist", combos, np.random.default_rng(0))
        check("B " + tag, "GB bootstrap lower bound (seed differs from step6)", 0.979, lo, 0.006)
        check("B " + tag, "GB bootstrap upper bound (seed differs from step6)", 1.075, hi, 0.006)
        wins = lambda m: sum(core.macro_rel(H3[H3.combo == c], m, "persist", [c]) < 1 for c in combos)
        check("B " + tag, "combinations where GB beats persistence (of 25)", 12, wins("GB"), 0)
        check("B " + tag, "combinations where SES beats persistence (of 25)", 8, wins("ses"), 0)
    T = pd.read_csv(os.path.join(RES, f"{tag}_intervals.csv"))
    g = T.groupby(["method", "alpha"]).agg(cov=("covered", "mean"), IS=("IS", "mean"))
    for (m, a), v in IV[tag]["cov"].items(): check("B " + tag, f"{label}: coverage {m} at {int((1-a)*100)}%", v, g.loc[(m, a), "cov"], 0.0015)
    for a, v in IV[tag]["isr"].items():
        check("B " + tag, f"{label}: interval-score ratio C/A at {int((1-a)*100)}%", v, g.loc[("C_learned", a), "IS"] / g.loc[("A_unscaled", a), "IS"], 0.0015)
    for (m, a), v in IV[tag]["hi"].items():
        s = T[(T.method == m) & (T.alpha == a) & (T.level_group == ">30%")]
        check("B " + tag, f"{label}: coverage {m} at {int((1-a)*100)}%, resistance >30%", v, s.covered.mean(), 0.0015)

# ---------------------------------------------------------------- C. optional full re-run (validation years only)
ap = argparse.ArgumentParser(); ap.add_argument("--rerun-validation"); ap.add_argument("--esac"); args = ap.parse_args()
def table(text):   # first 'PRIMARY METRIC' table -> {method: [h1..h5, h>=3]}
    out = {}; on = False
    for ln in text.splitlines():
        if "PRIMARY METRIC" in ln or "relative error vs persistence" in ln: on = True; continue
        m = re.match(r"^(drift|damped|ses|EN|GB)\s+([\d. ]+)$", ln.strip()) if on else None
        if m: out[m.group(1)] = [float(x) for x in m.group(2).split()]
        if on and len(out) == 5: break
    return out
def run(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True); return r.stdout + r.stderr
if args.rerun_validation:
    csv = os.path.abspath(args.rerun_validation)
    tmp = tempfile.mkdtemp(prefix="amr_verify_"); work = os.path.join(tmp, "scripts"); shutil.copytree(SCR, work)
    print("re-running validation-only analyses in", work, "(this takes a while)")
    # step6 --dry-run reads only 2005-2021; the --final switch is never used
    out6 = run([sys.executable, "step6_locked_test.py", "--dry-run", csv], work)
    ref6 = open(os.path.join(RES, "step6_dryrun.log")).read()
    a, b = table(out6), table(ref6)
    check("C rerun", "step6 --dry-run produced the primary table", True, len(a) == 5, None)
    for m in b:
        if m in a: check("C rerun", f"dry-run {m} macro ratio h>=3 (re-run vs archived log)", b[m][-1], a[m][-1], 0.0005)
    if os.path.exists(os.path.join(work, "dryrun_point_forecasts.csv")):
        new = pd.read_csv(os.path.join(work, "dryrun_point_forecasts.csv")); old = pd.read_csv(os.path.join(RES, "dryrun_point_forecasts.csv"))
        check("C rerun", "dry-run point forecasts: same number of rows", len(old), len(new), 0)
        if len(old) == len(new): check("C rerun", "dry-run GB forecasts: max absolute difference (pp)", 0.0, float((new.GB.values - old.GB.values).__abs__().max()), 1e-3)
    out3 = run([sys.executable, "step3b_strict_origin.py", csv], work)
    a, b = table(out3), table(open(os.path.join(RES, "step3b_validation_results.txt")).read())
    for m in b:
        if m in a: check("C rerun", f"step3b {m} macro ratio h>=3 (re-run vs archived)", b[m][-1], a[m][-1], 0.0005)
    if args.esac:
        out4 = run([sys.executable, "step4_consumption_test.py", csv, os.path.abspath(args.esac)], work)
        m = re.search(r"with/without ratio = ([\d.]+)\s+95% interval \[([\d.]+), ([\d.]+)\]", out4)
        for lab, v, k in (("ratio", 0.992, 1), ("lower", 0.984, 2), ("upper", 1.001, 3)):
            check("C rerun", f"H4 with/without {lab}", v, float(m.group(k)) if m else float("nan"), 0.0015)
    print("temporary files:", tmp)

# ---------------------------------------------------------------- report
bad = 0; last = None
print(f"\n{'check':74s} {'reported':>9s} {'recomputed':>10s}  result")
for sec, what, rep, got, tol in rows:
    if sec != last: print("-" * 105); last = sec
    ok = (rep == got) if tol is None else (abs(float(rep) - float(got)) <= tol)
    bad += (not ok)
    f = lambda x: f"{x:9.3f}" if isinstance(x, (float, np.floating)) else f"{str(x):>9s}"
    print(f"{sec[:8]:8s} {what[:64]:65s} {f(rep)} {f(got)}   {'PASS' if ok else 'FAIL'}")
print("-" * 105, f"\n{len(rows) - bad}/{len(rows)} checks passed")
sys.exit(1 if bad else 0)
