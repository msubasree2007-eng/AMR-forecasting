"""
h3_models.py - H3 (genomic case study): do NCBI gene frequencies improve one-/two-year-ahead forecasts of K. pneumoniae
carbapenem resistance beyond persistence?   All analyses behind the H3 results in one script.

Usage:  python h3_models.py PAIRS_LAG1 PAIRS_LAG2 FEATURES_N30     (the three CSVs written by h3_build_panel.py)
Needs:  pandas, numpy, scipy, scikit-learn.   Seeds are fixed (RF/GB random_state=0; bootstrap seeds 1 and 3).

Target of every model: the CHANGE  y(t+h) - y(t); forecast = y(t) + predicted change. Persistence = change of 0.
Validation: (a) leave-one-country-out (LOCO); (b) expanding window by target year (targets >= 2016, train on earlier targets).
Uncertainty: bootstrap over COUNTRIES (rows within a country are not independent).
Sections: 1 correlations | 2 persistence + residual | 3 LOCO models | 4 temporal models | 5 ranking skill | 6 sensitivity |
          7 genomic trend features | 8 lag-2 | 9 coefficients/importance (descriptive only)
"""
import sys, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import ElasticNetCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)

if len(sys.argv) < 4: sys.exit(__doc__)
d1 = pd.read_csv(sys.argv[1]); d2 = pd.read_csv(sys.argv[2]); f30 = pd.read_csv(sys.argv[3])
G = ["blaKPC_freq", "blaNDM_freq", "blaOXA-48_freq", "blaOXA-181_freq", "blaOXA-232_freq", "blaIMP_freq", "blaVIM_freq",
     "AnyCarbapenemase_freq", "Porin_lesion_freq", "ESBL_AmpC_freq", "Shannon_diversity"]
YT = ["Y_t"]
for d in (d1, d2): d["delta"] = d["Target_PctR"] - d["Y_t"]

# ------------------------------------------------------------------ models
class Persist:
    def fit(self, X, y, groups=None): return self
    def predict(self, X): return np.zeros(len(X))
class Drift:
    def fit(self, X, y, groups=None): self.m = np.mean(y); return self
    def predict(self, X): return np.full(len(X), self.m)
class ENet:
    def __init__(self, cols): self.cols = cols
    def fit(self, X, y, groups):
        Xs = X[self.cols].values; k = min(5, len(np.unique(groups)))
        splits = list(GroupKFold(n_splits=k).split(Xs, y, groups))
        self.sc = StandardScaler().fit(Xs)
        self.m = ElasticNetCV(l1_ratio=[.2, .5, .8, 1.0], n_alphas=40, cv=splits, max_iter=20000, random_state=0).fit(self.sc.transform(Xs), y)
        return self
    def predict(self, X): return self.m.predict(self.sc.transform(X[self.cols].values))
class RF:
    def __init__(self, cols): self.cols = cols
    def fit(self, X, y, groups=None):
        self.m = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5, random_state=0, n_jobs=-1).fit(X[self.cols].values, y); return self
    def predict(self, X): return self.m.predict(X[self.cols].values)
class GB:
    def __init__(self, cols): self.cols = cols
    def fit(self, X, y, groups=None):
        self.m = GradientBoostingRegressor(loss="huber", n_estimators=120, max_depth=2, learning_rate=0.05, subsample=0.8,
                                           min_samples_leaf=5, random_state=0).fit(X[self.cols].values, y); return self
    def predict(self, X): return self.m.predict(X[self.cols].values)

MODELS = {"M0 Persistence (Y_t)": lambda: Persist(), "M1 Constant drift": lambda: Drift(),
          "M2 ElasticNet  Y_t only": lambda: ENet(YT), "M3 ElasticNet  Y_t + genomic": lambda: ENet(YT + G),
          "M4 RandomForest Y_t only": lambda: RF(YT), "M5 RandomForest Y_t + genomic": lambda: RF(YT + G),
          "M6 GradBoost   Y_t + genomic": lambda: GB(YT + G)}
P0, M2, M3, M4, M5, M6 = (list(MODELS)[i] for i in (0, 2, 3, 4, 5, 6))

def run_loco(df, models):
    out = {k: np.zeros(len(df)) for k in models}
    for c in df.Country.unique():
        te = (df.Country == c).values; tr = ~te
        for k, f in models.items():
            out[k][te] = f().fit(df[tr], df.loc[tr, "delta"].values, df.loc[tr, "Country"].values).predict(df[te])
    return out

def run_temporal(df, models, start=2016, min_train=25):
    idx, out = [], {k: [] for k in models}
    for T in sorted(df.Target_Year.unique()):
        if T < start: continue
        tr = (df.Target_Year < T).values; te = (df.Target_Year == T).values
        if tr.sum() < min_train or te.sum() == 0: continue
        idx += list(np.where(te)[0])
        for k, f in models.items():
            out[k] += list(f().fit(df[tr], df.loc[tr, "delta"].values, df.loc[tr, "Country"].values).predict(df[te]))
    return np.array(idx), {k: np.array(v) for k, v in out.items()}

def metrics(df, preds, idx=None):
    idx = np.arange(len(df)) if idx is None else idx
    y, yt = df.Target_PctR.values[idx], df.Y_t.values[idx]; rows = []
    for k, p in preds.items():
        e = y - (yt + p); rows.append((k, np.mean(np.abs(e)), np.sqrt(np.mean(e ** 2)), np.median(np.abs(e))))
    return pd.DataFrame(rows, columns=["Model", "MAE", "RMSE", "MedAE"]).set_index("Model")

def cluster_boot(df, preds, base, model, idx=None, B=4000, seed=1):
    """paired difference in absolute error (model - base); bootstrap over countries. returns (mean diff, lo, hi, P(model better))"""
    rng = np.random.default_rng(seed); idx = np.arange(len(df)) if idx is None else idx
    sub = df.iloc[idx].reset_index(drop=True); y, yt = sub.Target_PctR.values, sub.Y_t.values
    diff = np.abs(y - (yt + preds[model])) - np.abs(y - (yt + preds[base]))
    cs = sub.Country.values; U = np.unique(cs); grp = {c: np.where(cs == c)[0] for c in U}; ds = []
    for _ in range(B):
        ii = np.concatenate([grp[c] for c in rng.choice(U, len(U), replace=True)]); ds.append(diff[ii].mean())
    ds = np.array(ds); return diff.mean(), np.percentile(ds, 2.5), np.percentile(ds, 97.5), (ds < 0).mean()

def report(df, label, models, with_temporal=True):
    print(f"\n=== {label}: LOCO, n={len(df)} pairs, {df.Country.nunique()} countries ===")
    loco = run_loco(df, models); print(metrics(df, loco).round(3).to_string())
    for m in list(models)[1:]:
        e, lo, hi, pb = cluster_boot(df, loco, list(models)[0], m)
        print(f"  {m:32s} dMAE vs persistence = {e:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  P(better)={pb:.2f}")
    out = {"loco": loco}
    if with_temporal:
        idx, tp = run_temporal(df, models)
        print(f"--- temporal expanding window (targets >= 2016), n={len(idx)} ---"); print(metrics(df, tp, idx).round(3).to_string())
        for m in list(models)[1:]:
            e, lo, hi, pb = cluster_boot(df, tp, list(models)[0], m, idx=idx)
            print(f"  {m:32s} dMAE vs persistence = {e:+.3f}  CI [{lo:+.3f}, {hi:+.3f}]  P(better)={pb:.2f}")
        out["temporal"] = (idx, tp)
    return out

# ================================================================== 1. correlations (lag 1)
print("#" * 70, "\n1. CORRELATIONS, lag 1 (n=%d pairs): pooled, then within-country (each variable minus its country mean)\n" % len(d1), "#" * 70, sep="")
dm = d1.copy()
for c in G + ["Target_PctR"]: dm[c + "_dm"] = dm[c] - dm.groupby("Country")[c].transform("mean")
rows = []
for c in G:
    r, _ = stats.pearsonr(d1[c], d1["Target_PctR"]); rho, p = stats.spearmanr(d1[c], d1["Target_PctR"])
    rw, pw = stats.pearsonr(dm[c + "_dm"], dm["Target_PctR_dm"]); rows.append((c, r, rho, p, rw, pw))
print(pd.DataFrame(rows, columns=["feature", "pooled_pearson", "pooled_spearman", "spearman_p", "within_pearson", "within_p"]).set_index("feature").round(3).to_string())

# ================================================================== 2. persistence and residual analysis
print("\n" + "#" * 70, "\n2. PERSISTENCE and what is left over\n", "#" * 70, sep="")
r, p = stats.pearsonr(d1["Y_t"], d1["Target_PctR"]); sl, ic, rr, _, _ = stats.linregress(d1["Y_t"], d1["Target_PctR"])
print(f"Y(t) -> Y(t+1): r={r:.3f}, R2={rr**2:.4f}; persistence MAE={d1.delta.abs().mean():.3f}, RMSE={np.sqrt((d1.delta**2).mean()):.3f}")
d1["resid"] = d1["Target_PctR"] - (ic + sl * d1["Y_t"])
dr = d1.copy()
for c in G + ["resid"]: dr[c + "_dm"] = dr[c] - dr.groupby("Country")[c].transform("mean")
print("genomic feature vs residual after Y(t): pooled r, p | within-country r, p")
for c in G:
    a, pa = stats.pearsonr(d1[c], d1["resid"]); b, pb = stats.pearsonr(dr[c + "_dm"], dr["resid_dm"])
    print(f"  {c:25s} pooled {a:+.3f} (p={pa:.3f}) | within {b:+.3f} (p={pb:.3f})")

# ================================================================== 3-4. LOCO and temporal models, lag 1
print("\n" + "#" * 70, "\n3-4. FORECASTING MODELS, lag 1\n", "#" * 70, sep="")
R1 = report(d1, "ALL", MODELS)
print("\nABLATION (does adding genomic features help within the same model class?)  dMAE = with-genomic minus rate-only")
for a, b in [(M2, M3), (M4, M5)]:
    e, lo, hi, pb = cluster_boot(d1, R1["loco"], a, b); print(f"  LOCO     {b} - {a}: {e:+.3f} CI [{lo:+.3f}, {hi:+.3f}] P(genomic better)={pb:.2f}")
    idx, tp = R1["temporal"]; e, lo, hi, pb = cluster_boot(d1, tp, a, b, idx=idx); print(f"  TEMPORAL {b} - {a}: {e:+.3f} CI [{lo:+.3f}, {hi:+.3f}] P(genomic better)={pb:.2f}")

# ================================================================== 5. ranking skill
print("\n" + "#" * 70, "\n5. DOES THE MODEL RANK WHICH COUNTRY-YEARS WILL RISE MORE? Spearman(pred change, actual change), LOCO\n", "#" * 70, sep="")
rng = np.random.default_rng(3); cs = d1.Country.values; U = np.unique(cs); grp = {c: np.where(cs == c)[0] for c in U}
for k in list(MODELS)[2:]:
    pz = R1["loco"][k]; rho = stats.spearmanr(pz, d1.delta)[0]; bs = []
    for _ in range(2000):
        ii = np.concatenate([grp[c] for c in rng.choice(U, len(U), replace=True)])
        if np.std(pz[ii]) > 0: bs.append(stats.spearmanr(pz[ii], d1.delta.values[ii])[0])
    print(f"  {k:32s} rho={rho:+.3f}  95% CI [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")

# ================================================================== 6. sensitivity (LOCO, MAE)
print("\n" + "#" * 70, "\n6. SENSITIVITY (LOCO MAE)\n", "#" * 70, sep="")
SENS = {"All (baseline)": d1,
        "Drop GLASS (ECDC only)": d1[~d1.Country.isin(["South Africa", "India"])],
        "Drop Norway": d1[d1.Country != "Norway"],
        "Drop Romania 2013 (largest jump)": d1[~((d1.Country == "Romania") & (d1.Feature_Year == 2013))],
        "Feature-year NCBI N >= 50": d1[d1.N_isolates_feature_year >= 50],
        "Target N tested >= 500": d1[d1.Target_N_tested >= 500]}
for lab, df in SENS.items():
    df = df.reset_index(drop=True); m = metrics(df, run_loco(df, {k: MODELS[k] for k in (P0, M3, M4, M5)}))["MAE"]
    print(f"  {lab:34s} n={len(df):3d} | Persist {m[P0]:.3f} | EN+gen {m[M3]:.3f} | RF Yt {m[M4]:.3f} | RF+gen {m[M5]:.3f}")
print("  (the largest-jump row is identified by country/year, not hard-coded by value)")
print("  ten largest persistence errors:"); print(d1.assign(abs_err=d1.delta.abs()).sort_values("abs_err", ascending=False)
      [["Country", "Feature_Year", "Target_Year", "Y_t", "Target_PctR", "delta", "Target_N_tested"]].head(10).round(2).to_string(index=False))
print("  share of total persistence error from the 10 largest jumps: %.2f" % (d1.delta.abs().sort_values(ascending=False).head(10).sum() / d1.delta.abs().sum()))

# ================================================================== 7. genomic TREND features (change from prior year)
print("\n" + "#" * 70, "\n7. GENOMIC TREND FEATURES (feature(t) - feature(t-1)); needs the prior-year feature row\n", "#" * 70, sep="")
fc = [c for c in f30.columns if c.endswith("_freq") or c == "Shannon_diversity"]
prev = f30[["Country", "Year"] + fc].copy(); prev["Year"] += 1
prev = prev.rename(columns={c: c + "_prev" for c in fc}).rename(columns={"Year": "Feature_Year"})
t = d1.merge(prev, on=["Country", "Feature_Year"], how="inner")
for c in fc: t["d_" + c] = t[c] - t[c + "_prev"]
t = t.reset_index(drop=True); DG = ["d_" + c for c in G]
print("pairs with a prior-year feature row:", len(t), "| countries:", t.Country.nunique())
TM = {"T0 Persistence": lambda: Persist(), "T1 EN  Y_t + level": lambda: ENet(YT + G), "T2 EN  Y_t + trend(d)": lambda: ENet(YT + DG),
      "T3 EN  Y_t + level + trend": lambda: ENet(YT + G + DG), "T4 RF  Y_t + level": lambda: RF(YT + G),
      "T5 RF  Y_t + trend(d)": lambda: RF(YT + DG), "T6 RF  Y_t + level + trend": lambda: RF(YT + G + DG), "T7 RF  Y_t only": lambda: RF(YT)}
o = run_loco(t, TM); print(metrics(t, o).round(3).to_string())
for m in list(TM)[1:]:
    e, lo, hi, pb = cluster_boot(t, o, "T0 Persistence", m); print(f"  {m:30s} dMAE vs persistence={e:+.3f} CI [{lo:+.3f}, {hi:+.3f}] P(better)={pb:.2f}")
for a, b in [("T1 EN  Y_t + level", "T3 EN  Y_t + level + trend"), ("T4 RF  Y_t + level", "T6 RF  Y_t + level + trend"), ("T7 RF  Y_t only", "T5 RF  Y_t + trend(d)")]:
    e, lo, hi, pb = cluster_boot(t, o, a, b); print(f"  ADD-TREND {b} - {a}: {e:+.3f} CI [{lo:+.3f}, {hi:+.3f}] P(better)={pb:.2f}")

# ================================================================== 8. lag 2
print("\n" + "#" * 70, "\n8. TWO YEARS AHEAD (lag 2)\n", "#" * 70, sep="")
d2 = d2.reset_index(drop=True); print("persistence MAE lag2: %.3f" % d2.delta.abs().mean())
R2 = report(d2, "LAG 2", MODELS)
for a, b in [(M2, M3), (M4, M5)]:
    e, lo, hi, pb = cluster_boot(d2, R2["loco"], a, b); print(f"  ABLATION LOCO {b} - {a}: {e:+.3f} CI [{lo:+.3f}, {hi:+.3f}] P(genomic better)={pb:.2f}")

# ================================================================== 9. descriptive only
print("\n" + "#" * 70, "\n9. DESCRIPTIVE ONLY (fitted on all lag-1 pairs; NOT out-of-sample evidence)\n", "#" * 70, sep="")
en = ENet(YT + G).fit(d1, d1.delta.values, d1.Country.values); coef = pd.Series(en.m.coef_, index=YT + G)
print(f"ElasticNet alpha={en.m.alpha_:.4f} l1_ratio={en.m.l1_ratio_:.2f} intercept={en.m.intercept_:.3f}; non-zero coefficients:")
print(coef[coef != 0].round(4).to_string()); print("zeroed:", [c for c in coef.index if coef[c] == 0])
rf = RF(YT + G).fit(d1, d1.delta.values)
pi = permutation_importance(rf.m, d1[YT + G].values, d1.delta.values, n_repeats=30, random_state=0, scoring="neg_mean_absolute_error")
print("RF permutation importance (in-sample):"); print(pd.Series(pi.importances_mean, index=YT + G).sort_values(ascending=False).round(4).head(6).to_string())
