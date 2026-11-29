"""
STEP 7 - Added evaluation checks requested in review (does NOT run the locked test, does NOT fit anything on 2022+).
Usage
  python step7_added_metrics.py validation ECDC_surveillance_data_Antimicrobial_resistance__1_.csv   # refits EN/GB on validation years (2019-2021) only, same code path as step3d
  python step7_added_metrics.py csv locked_point_forecasts.csv                                        # read-only: re-scores the ALREADY SAVED locked forecasts, no model is fitted
Needs step3b_strict_origin.py in the same folder for 'validation' mode.  Output: printed report + step7_<mode>_report.txt
Sections: A metrics (MAE/RMSE/MASE) | B aggregation | C near-zero treatments | D horizons | E country clustering
MASE scale = mean absolute one-year change over the 4 changes observed up to the origin (d1..d4), i.e. the in-sample naive error.
"""
import sys, io, re
import numpy as np, pandas as pd
MODE, SRC = sys.argv[1], sys.argv[2]
METHODS = ["persist", "ses", "drift", "damped", "EN", "GB"]; MIN_ROWS = 15; B = 2000
rng = np.random.default_rng(0)
buf = io.StringIO()
def out(*a):
    s = " ".join(str(x) for x in a); print(s); buf.write(s + "\n")

# ---------------- data ----------------
if MODE == "validation":
    src = open("step3b_strict_origin.py").read()
    src = re.sub(r'\nrun\("registered"\)\s*\nrun\("origin_only"\)\s*$', "\n", src.strip() + "\n")
    sys.argv = [sys.argv[0], SRC]; ns = {"__name__": "f"}; exec(compile(src, "s", "exec"), ns)
    build, fit_origin, VS, VE = ns["build"], ns["fit_origin"], ns["VALID_START"], ns["VALID_END"]
    R, X = build("registered"); va = R.target_year.between(VS, VE); assert R.target_year.max() <= VE
    for k in ("EN", "GB"):
        pr = pd.Series(np.nan, index=R.index)
        for O in range(VS - 5, VE): pr = pr.fillna(fit_origin(R, X, k, O, va))
        R[k] = pr
    V = R[va].copy(); label = f"VALIDATION {VS}-{VE}"
else:
    V = pd.read_csv(SRC); label = "LOCKED TEST (saved forecasts, read-only)"
V = V.dropna(subset=METHODS).copy()
sc = V[["d1", "d2", "d3", "d4"]].abs().mean(axis=1); V["scale"] = sc.where(sc > 0)
out("=" * 70, "\n", label, "| rows:", len(V), "| countries:", V.country.nunique(), "| combos:", V.combo.nunique())

# ---------------- helpers ----------------
class Prep:
    def __init__(s, D, combos):
        s.D = D.reset_index(drop=True); s.cid = pd.Categorical(s.D.combo, categories=combos).codes; s.k = len(combos)
        s.cc = np.where(s.cid >= 0, s.cid, 0); s.inset = s.cid >= 0
        s.cs = pd.factorize(s.D.country)[0]; s.G = s.cs.max() + 1; s.h = s.D.h.values; s.n = len(s.D)
        s.err = {m: (s.D.target - s.D[m]).values for m in METHODS}; s.sc = s.D.scale.values
def loss(P, m, metric):
    e = P.err[m]
    return np.abs(e) if metric == "mae" else e ** 2 if metric == "rmse" else np.abs(e) / P.sc
def percombo(P, m, metric, mask, w):
    l = loss(P, m, metric); ok = mask & P.inset & ~np.isnan(P.sc) if metric == "mase" else mask & P.inset
    wo = np.where(ok, w, 0.0); l0 = np.where(ok, l, 0.0)
    S = np.bincount(P.cc, l0 * wo, P.k); C = np.bincount(P.cc, wo, P.k); mean = np.divide(S, C, out=np.zeros(P.k), where=C > 0)
    return (np.sqrt(mean) if metric == "rmse" else mean), C
def ratio(P, num, den, metric="mae", mask=None, w=None, agg="geo", floor=0.0, wins=None, drop=()):
    mask = np.ones(P.n, bool) if mask is None else mask; w = np.ones(P.n) if w is None else w
    a, C = percombo(P, num, metric, mask, w); b, _ = percombo(P, den, metric, mask, w)
    bb = np.maximum(b, floor); ok = (C > 0) & (a > 0) & (bb > 0)
    for j in drop: ok[j] = False
    r = a[ok] / bb[ok]
    if wins: r = np.clip(r, wins[0], wins[1])
    if r.size == 0: return np.nan
    return float(np.exp(np.mean(np.log(r)))) if agg == "geo" else float(np.mean(r)) if agg == "arith" else float(np.median(r))
def pooled(P, num, den, metric, mask):
    l1, l0 = loss(P, num, metric), loss(P, den, metric); ok = mask & P.inset & (~np.isnan(P.sc) if metric == "mase" else True)
    if metric == "rmse": return float(np.sqrt(l1[ok].mean() / l0[ok].mean()))
    return float(l1[ok].mean() / l0[ok].mean())
def draw(P, mode):
    if mode == "cluster": return np.bincount(rng.integers(0, P.G, P.G), minlength=P.G).astype(float)[P.cs]
    return np.bincount(rng.integers(0, P.n, P.n), minlength=P.n).astype(float)
def ci(vals): v = np.array(vals); v = v[~np.isnan(v)]; return np.percentile(v, 2.5), np.percentile(v, 97.5)

H3 = V[V.h >= 3]; allc = [c for c, k in H3.groupby("combo").size().items() if k >= MIN_ROWS]
P = Prep(V, allc); m3 = P.h >= 3
out("combos with >=15 scored rows at h>=3:", len(allc))

# ---------------- A: MAE / RMSE / MASE ----------------
out("\nA. METRIC COMPARISON at h>=3 (ratio to persistence; macro = geometric mean over combos; pooled = ratio of all-row means)")
out(f"{'method':8s} {'MAE macro':>10s} {'RMSE macro':>11s} {'MASE macro':>11s} | {'MAE pooled':>10s} {'RMSE pooled':>11s} {'MASE pooled':>11s}")
for m in ["ses", "drift", "damped", "EN", "GB"]:
    out(f"{m:8s} " + f"{ratio(P,m,'persist','mae',m3):10.3f} {ratio(P,m,'persist','rmse',m3):11.3f} {ratio(P,m,'persist','mase',m3):11.3f} | "
        + f"{pooled(P,m,'persist','mae',m3):10.3f} {pooled(P,m,'persist','rmse',m3):11.3f} {pooled(P,m,'persist','mase',m3):11.3f}")
out("absolute pooled h>=3:  MAE(pp)", {m: round(float(np.abs(P.err[m][m3]).mean()), 2) for m in ["persist", "ses", "EN", "GB"]},
    "| RMSE(pp)", {m: round(float(np.sqrt((P.err[m][m3] ** 2).mean())), 2) for m in ["persist", "ses", "EN", "GB"]},
    "| MASE", {m: round(float(np.nanmean(np.abs(P.err[m][m3]) / P.sc[m3])), 2) for m in ["persist", "ses", "EN", "GB"]})
out("rank order by macro MAE vs macro RMSE vs macro MASE (does the conclusion depend on the metric?):")
for met in ("mae", "rmse", "mase"):
    r = {m: ratio(P, m, "persist", met, m3) for m in ["ses", "drift", "damped", "EN", "GB"]}; out(" ", met, sorted(r, key=r.get))

# ---------------- B: aggregation ----------------
out("\nB. AGGREGATION ACROSS COMBINATIONS at h>=3 (MAE ratio to persistence)")
out(f"{'method':8s} {'geometric':>9s} {'arithmetic':>10s} {'median':>7s} {'pooled':>7s}")
for m in ["ses", "EN", "GB", "drift", "damped"]:
    out(f"{m:8s} {ratio(P,m,'persist','mae',m3,agg='geo'):9.3f} {ratio(P,m,'persist','mae',m3,agg='arith'):10.3f} {ratio(P,m,'persist','mae',m3,agg='median'):7.3f} {pooled(P,m,'persist','mae',m3):7.3f}")
a, _ = percombo(P, "persist", "mae", m3, np.ones(P.n)); b, _ = percombo(P, "GB", "mae", m3, np.ones(P.n))
sym = np.log(b / a); out(f"GB per-combo log-ratio: mean {sym.mean():.3f}; share of combos with GB better than persistence {np.mean(b<a):.2f}; "
    f"symmetry check: geometric(ratio)*geometric(1/ratio) = {np.exp(sym.mean())*np.exp((-sym).mean()):.3f} (arithmetic mean of r and 1/r would be >1)")

# ---------------- C: near-zero treatments ----------------
out("\nC. NEAR-ZERO PERSISTENCE ERROR: alternative treatments, GB and SES at h>=3 (macro MAE ratio)")
pm, _ = percombo(P, "persist", "mae", m3, np.ones(P.n)); small = [allc[j] for j in range(len(allc)) if pm[j] < 0.5]
out("combos with persistence MAE < 0.5 pp:", small, "| min persistence MAE:", round(float(pm.min()), 3), allc[int(pm.argmin())])
ds = tuple(j for j in range(len(allc)) if pm[j] < 0.5)
var = {"none (primary)": {}, "floor 0.25 pp": dict(floor=.25), "floor 0.5 pp": dict(floor=.5), "floor 1.0 pp": dict(floor=1.0),
       "winsorise ratios [0.5,2]": dict(wins=(.5, 2)), "drop combos with persist MAE<0.5": dict(drop=ds), "median instead of geometric": dict(agg="median")}
out(f"{'treatment':34s} {'GB':>7s} {'SES':>7s} {'EN':>7s}")
for k, kw in var.items(): out(f"{k:34s} " + " ".join(f"{ratio(P,m,'persist','mae',m3,**kw):7.3f}" for m in ("GB", "SES".lower(), "EN")))
loo = {allc[j]: ratio(P, "GB", "persist", "mae", m3, drop=(j,)) for j in range(len(allc))}
lo_k, hi_k = min(loo, key=loo.get), max(loo, key=loo.get)
out(f"leave-one-combination-out, GB: min {loo[lo_k]:.3f} (drop {lo_k}) | max {loo[hi_k]:.3f} (drop {hi_k}) | full {ratio(P,'GB','persist','mae',m3):.3f}")

# ---------------- D: horizons ----------------
out("\nD. ACROSS HORIZONS (fixed set of combos with >=15 rows at every horizon; country-cluster bootstrap, B=%d)" % B)
c5 = [c for c in V.groupby("combo").size().index if all(((V.combo == c) & (V.h == k)).sum() >= MIN_ROWS for k in range(1, 6))]
P5 = Prep(V, c5); hm = {k: P5.h == k for k in range(1, 6)}; out("combos in fixed set:", len(c5))
def lr(w, m, k): return np.log(ratio(P5, m, "persist", "mae", hm[k], w))
res = {m: [] for m in ("GB", "ses")}
for _ in range(B):
    w = draw(P5, "cluster")
    for m in res: res[m].append([lr(w, m, k) for k in range(1, 6)])
for m in ("GB", "ses"):
    arr = np.array(res[m]); pt = [lr(np.ones(P5.n), m, k) for k in range(1, 6)]
    out(f"{m.upper():4s} ratio by horizon: " + "  ".join(f"h{k} {np.exp(pt[k-1]):.3f} [{np.exp(ci(arr[:,k-1])[0]):.3f},{np.exp(ci(arr[:,k-1])[1]):.3f}]" for k in range(1, 6)))
    for (a_, b_) in ((1, 3), (1, 5), (3, 5)):
        d = arr[:, b_ - 1] - arr[:, a_ - 1]; p = lambda v: float(np.exp(v))
        out(f"     paired change h{a_}->h{b_}: ratio-of-ratios {p(pt[b_-1]-pt[a_-1]):.3f} [{p(ci(d)[0]):.3f},{p(ci(d)[1]):.3f}]")
    hs = np.arange(1, 6); sl = (arr - arr.mean(1, keepdims=True)) @ (hs - hs.mean()) / ((hs - hs.mean()) ** 2).sum()
    s0 = np.polyfit(hs, pt, 1)[0]; out(f"     slope of log-ratio per extra year: {s0:+.4f} [{ci(sl)[0]:+.4f},{ci(sl)[1]:+.4f}]  (interval excluding 0 = horizons differ systematically)")

# ---------------- E: clustering ----------------
out("\nE. COUNTRY CLUSTERING (GB vs persistence, h>=3, macro MAE ratio)")
cnt = pd.Series(P.cs[m3]).value_counts(); share = cnt / cnt.sum()
out(f"countries in scored rows: {P.G} | rows per country: median {int(cnt.median())}, min {cnt.min()}, max {cnt.max()} | largest share {share.max():.3f} | effective clusters 1/sum(share^2): {1/(share**2).sum():.1f}")
est = ratio(P, "GB", "persist", "mae", m3)
bc = [ratio(P, "GB", "persist", "mae", m3, draw(P, "cluster")) for _ in range(B)]
br = [ratio(P, "GB", "persist", "mae", m3, draw(P, "row")) for _ in range(B)]
jk = np.array([ratio(P, "GB", "persist", "mae", m3, (P.cs != g).astype(float)) for g in range(P.G)])
from math import sqrt
se = sqrt((P.G - 1) / P.G * ((jk - jk.mean()) ** 2).sum()); from scipy import stats; t = stats.t.ppf(.975, P.G - 1)
out(f"point estimate {est:.3f}")
out(f"  row-level bootstrap (ignores clustering):   [{ci(br)[0]:.3f}, {ci(br)[1]:.3f}]  width {ci(br)[1]-ci(br)[0]:.3f}")
out(f"  country-cluster percentile bootstrap (primary): [{ci(bc)[0]:.3f}, {ci(bc)[1]:.3f}]  width {ci(bc)[1]-ci(bc)[0]:.3f}")
out(f"  delete-one-country jackknife, t({P.G-1}) interval: [{est-t*se:.3f}, {est+t*se:.3f}]  width {2*t*se:.3f}  (SE {se:.4f})")
out(f"  leave-one-country-out range: {jk.min():.3f} (drop {pd.factorize(P.D.country)[1][int(jk.argmin())]}) to {jk.max():.3f} (drop {pd.factorize(P.D.country)[1][int(jk.argmax())]})")
out("Reading: if the jackknife-t interval is clearly wider than the percentile bootstrap, the primary intervals are likely too narrow with ~30 clusters;")
out("if the gate decision (upper bound < 1?) is the same under all three, the conclusion does not depend on the interval method.")
open(f"step7_{MODE}_report.txt", "w").write(buf.getvalue())
