"""
h3_build_panel.py - H3 (genomic case study): raw NCBI + ECDC + GLASS files  ->  country-year panel  ->  lagged forecasting pairs.

Usage:
  python h3_build_panel.py NCBI_TSV ECDC_CSV GLASS_CSV [out_dir]
    NCBI_TSV   NCBI Pathogen Detection isolates export, K. pneumoniae, with a "Collection date" column (isolates11.tsv)
    ECDC_CSV   ECDC Surveillance Atlas AMR export (ECDC_surveillance_data_Antimicrobial_resistance__1_.csv)
    GLASS_CSV  glass_meropenem_south_africa_india.csv (see note below)  OR a raw GLASS export (two-block CSV with a
               'CountryTerritoryArea' header row) - the script detects which one it got.
Writes (out_dir, default "."):  h3_panel_v2.csv, h3_features_n30.csv, h3_pairs_lag1.csv, h3_pairs_lag2.csv
Needs: pandas, numpy

Steps (each reproduces what was done interactively and reported in the progress report):
 1. NCBI isolates -> drop impossible collection years (<1990 or >2026); drop carriage/screening sources (feces, rectal, stool, ...);
    country = text before ':' in Location (aliases: Russia->Russian Federation, South Korea->Republic of Korea, Czech Republic->Czechia).
 2. Per country-year: share of isolates carrying each gene (blaKPC, blaNDM, blaOXA-48, blaOXA-181, blaOXA-232, blaIMP, blaVIM),
    any carbapenemase, porin lesion (ompK35/ompK36), ESBL/AmpC, and Shannon diversity of all AMR genes detected. Gene call = text match
    in the 'AMR genotypes' field. Country-years with < 30 isolates are dropped (not padded).
 3. Targets: ECDC "Klebsiella pneumoniae|Carbapenems" % resistant + total tested (all ECDC countries); GLASS meropenem % resistant
    (South Africa, India). ECDC = resistant to >= 1 of imipenem/meropenem, invasive isolates; GLASS = meropenem only, bloodstream.
 4. Panel = inner join on Country+Year (164 rows; one row, Sweden 2006, has a null ECDC target and is dropped in step 5).
 5. Lagged pairs: features at year t, target (and its N) at year t+lag, only when both years exist for that country.
Note on GLASS_CSV: the meropenem values for South Africa and India were transcribed from the dashboard table pasted into the project chat;
    verify against your own export (use the raw export with --glass-export semantics: just pass that file).
"""
import re, sys, os
import numpy as np, pandas as pd

if len(sys.argv) < 4:
    sys.exit(__doc__)
NCBI, ECDC, GLASS = sys.argv[1:4]
OUT = sys.argv[4] if len(sys.argv) > 4 else "."
os.makedirs(OUT, exist_ok=True)
MIN_ISOLATES = 30
ALIAS = {"Russia": "Russian Federation", "South Korea": "Republic of Korea", "Czech Republic": "Czechia"}
CARRIAGE = r"feces|fecal|faeces|stool|rectal|perianal|anal|gut|intestin"
GENES = {"blaKPC": r"blaKPC", "blaNDM": r"blaNDM", "blaOXA-48": r"blaOXA-48(?!\d)", "blaOXA-181": r"blaOXA-181",
         "blaOXA-232": r"blaOXA-232", "blaIMP": r"blaIMP", "blaVIM": r"blaVIM"}

# ---------------------------------------------------------------- 1-2. NCBI -> genomic features
nc = pd.read_csv(NCBI, sep="\t", quoting=3, dtype=str, low_memory=False)          # quoting=3: quotes inside fields are literal
nc["year"] = nc["Collection date"].str.extract(r"^(\d{4})")[0].astype(float)
nc = nc[nc["year"].between(1990, 2026)].copy()
nc["country"] = nc["Location"].fillna("").str.split(":").str[0].str.strip().replace(ALIAS)
nc = nc[~nc["Isolation source"].fillna("").str.contains(CARRIAGE, case=False, regex=True)].copy()
geno = nc["AMR genotypes"].fillna("")
for k, pat in GENES.items(): nc["f_" + k] = geno.str.contains(pat, regex=True)
nc["f_any"] = nc[["f_" + k for k in GENES]].any(axis=1)
nc["f_porin"] = geno.str.contains(r"ompK3[56]", regex=True)
nc["f_esbl"] = geno.str.contains(r"blaCTX-M|blaSHV-1[0-9]|blaDHA|blaCMY|blaACT|blaFOX", regex=True)

def shannon(series):
    genes = []
    for g in series.dropna():
        genes += [x.split("=")[0].strip() for x in g.split(",") if x.strip()]
    if not genes: return np.nan
    p = pd.Series(genes).value_counts(normalize=True)
    return float(-(p * np.log(p)).sum())

rows = []
for (c, y), g in nc.groupby(["country", "year"]):
    r = {"Country": c, "Year": int(y), "N_isolates_used": len(g)}
    for k in GENES: r[f"{k}_freq"] = round(g["f_" + k].mean(), 4)
    r["AnyCarbapenemase_freq"] = round(g["f_any"].mean(), 4)
    r["Porin_lesion_freq"] = round(g["f_porin"].mean(), 4)
    r["ESBL_AmpC_freq"] = round(g["f_esbl"].mean(), 4)
    r["Shannon_diversity"] = round(shannon(g["AMR genotypes"]), 4)
    rows.append(r)
feat = pd.DataFrame(rows)
print("NCBI isolates after cleaning:", len(nc), "| country-years:", len(feat))

# ---------------------------------------------------------------- 3. targets
ec = pd.read_csv(ECDC, encoding="utf-8-sig"); ec["Indicator"] = ec["Indicator"].str.strip()
ec["NumValue"] = pd.to_numeric(ec["NumValue"], errors="coerce"); ec["Time"] = pd.to_numeric(ec["Time"], errors="coerce")
kp = ec[ec["Population"] == "Klebsiella pneumoniae|Carbapenems"]
pr = kp[kp["Indicator"] == "R - resistant isolates, percentage"][["RegionName", "Time", "NumValue"]].rename(columns={"RegionName": "Country", "Time": "Year", "NumValue": "Target_PctR"})
tt = kp[kp["Indicator"] == "Total tested isolates"][["RegionName", "Time", "NumValue"]].rename(columns={"RegionName": "Country", "Time": "Year", "NumValue": "Target_N_tested"})
ecdc = pr.merge(tt, on=["Country", "Year"]); ecdc["Year"] = ecdc["Year"].astype(int)
ecdc["Target_Source"] = "ECDC EARS-Net (carbapenems, invasive)"

head = open(GLASS, encoding="utf-8-sig").read(2000)
if "CountryTerritoryArea" in head:                                                 # raw GLASS export (two blocks)
    lines = open(GLASS, encoding="utf-8-sig").read().splitlines()
    h = [i for i, l in enumerate(lines) if "CountryTerritoryArea" in l][0]
    g = pd.read_csv(GLASS, skiprows=h).rename(columns={"CountryTerritoryArea": "Country", "AbTargets": "Antibiotic"})
else:
    g = pd.read_csv(GLASS)
g = g[(g["Antibiotic"] == "Meropenem") & g["Country"].isin(["South Africa", "India"])]
glass = g.rename(columns={"PercentResistant": "Target_PctR", "InterpretableAST": "Target_N_tested"})[["Country", "Year", "Target_PctR", "Target_N_tested"]].copy()
glass["Target_Source"] = "WHO GLASS (meropenem, bloodstream)"
tgt = pd.concat([ecdc, glass], ignore_index=True)

# ---------------------------------------------------------------- 4. panel
panel = feat.merge(tgt, on=["Country", "Year"], how="inner")
panel = panel[panel["N_isolates_used"] >= MIN_ISOLATES].sort_values(["Country", "Year"]).reset_index(drop=True)
panel.to_csv(f"{OUT}/h3_panel_v2.csv", index=False)
# feature table for ALL qualifying country-years of the panel countries (incl. years without a target); used for prior-year trend features
f30 = feat[feat.Country.isin(panel.Country.unique()) & (feat.N_isolates_used >= MIN_ISOLATES)].sort_values(["Country", "Year"])
f30.to_csv(f"{OUT}/h3_features_n30.csv", index=False)
print("panel rows:", len(panel), "| countries:", panel.Country.nunique(), "| rows with null target:", int(panel.Target_PctR.isna().sum()))

# ---------------------------------------------------------------- 5. lagged pairs  (features at t -> target at t+lag)
FEATS = [f"{k}_freq" for k in GENES] + ["AnyCarbapenemase_freq", "Porin_lesion_freq", "ESBL_AmpC_freq", "Shannon_diversity"]
P = panel.dropna(subset=["Target_PctR"])
pairs = []
for c, g in P.groupby("Country"):
    byyear = g.set_index("Year")
    for yr, r in byyear.iterrows():
        for lag in (1, 2):
            if yr + lag in byyear.index:
                t = byyear.loc[yr + lag]
                rec = {"Country": c, "Feature_Year": int(yr), "Target_Year": int(yr + lag), "Lag": lag,
                       "N_isolates_feature_year": r["N_isolates_used"], **{f: r[f] for f in FEATS},
                       "Target_PctR": t["Target_PctR"], "Target_N_tested": t["Target_N_tested"], "Y_t": r["Target_PctR"]}
                pairs.append(rec)
pairs = pd.DataFrame(pairs).sort_values(["Lag", "Country", "Feature_Year"]).reset_index(drop=True)
for lag in (1, 2):
    s = pairs[pairs.Lag == lag]
    s.to_csv(f"{OUT}/h3_pairs_lag{lag}.csv", index=False)
    print(f"lag {lag}: {len(s)} pairs, {s.Country.nunique()} countries")
