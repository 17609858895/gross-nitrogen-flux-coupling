# -*- coding: utf-8 -*-
"""Data loading, corrections, feature construction and fold generators.

Data: Byun et al. (2024) Scientific Data 11:1022, doi:10.6084/m9.figshare.26886070
Seven gross N fluxes (mg N kg-1 d-1) are modelled as log10(rate) of detected records.
"""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("GROSSN_DATA", ROOT / "data"))
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

FLUXES = ["GNM", "GNR", "GNRa", "GNRh", "INH4", "INO3", "DNRA"]
MAIN5 = ["GNM", "GNR", "INH4", "INO3", "DNRA"]          # without the two parts of GNR
K = len(FLUXES)
IDX = {f: i for i, f in enumerate(FLUXES)}
# fluxes that would turn the target into an arithmetic identity are hidden
HIDE = {"GNR": ["GNRa", "GNRh"], "GNRa": ["GNRh"], "GNRh": ["GNRa"]}
LABEL = {"GNM": 1, "INH4": 1, "GNR": 2, "GNRa": 2, "GNRh": 2, "INO3": 2, "DNRA": 2}   # 1 = 15NH4, 2 = 15NO3; the split of GNR into GNRa and GNRh needs both


def label_pair(a, b):
    """15N label from which two fluxes are derived."""
    return "both" if {a, b} & {"GNRa", "GNRh"} else "same" if LABEL[a] == LABEL[b] else "different"


NUM_RAW = ["KC18_MAT", "KC18_MAP", "Elevation", "Top_cm", "Bottom_cm", "Clay_perc", "Silt_perc", "Sand_perc", "WHC", "WFPS",
           "Soil_pH", "TOC", "TN", "C_N", "Ammonium", "Nitrate", "MBC", "MBN"]
LOG_FEATS = ["KC18_MAP", "Elevation", "TOC", "TN", "C_N", "Ammonium", "Nitrate", "MBC", "MBN"]
CAT_FEATS = ["Ecosystem", "Biome", "KC18_main", "Study_type", "N_fertilized", "WRB_rsg", "Soil_horiz", "Soil_texture_class",
             "Leaf_grow", "Leaf_long", "Approach"]

# ---------------------------------------------------------------- corrections to the released table
# records whose rates repeat those of an earlier paper from the same plots (the earlier paper is kept)
DUPLICATES = [50, 60, 93, 105, 106, 107, 111, 112, 113, 213, 214, 217, 237, 244, 245, 282, 283, 306, 348]
LAT_SIGN = "10.1080/03650340.2012.730144"               # German site printed in the southern hemisphere
COUNTRY = {"10.1111/j.1365-2486.2009.02089.x": "New Zealand", "10.1111/j.1365-2486.2008.01759.x": "Australia"}


def corrected(verbose=False):
    df = pd.read_excel(DATA / "Global_N_Dataset.xlsx", sheet_name="Dataset_Global_N")
    st = pd.read_excel(DATA / "studies_table.xlsx", usecols=["ID", "Approach"])
    df = df.merge(st, on="ID", how="left")
    log = {"released records": len(df), "released studies": df.DOI.nunique()}
    df = df[~df.ID.isin(DUPLICATES)].reset_index(drop=True)
    log["repeated records removed"] = len(DUPLICATES)
    m = df.DOI == LAT_SIGN
    df.loc[m, "LATDD"] = df.loc[m, "LATDD"].abs(); log["latitude sign"] = int(m.sum())
    for d, c in COUNTRY.items():
        df.loc[df.DOI == d, "Country"] = c
    log["country label"] = int(df.DOI.isin(COUNTRY).sum())
    m = (df.KC18_MAT == 0) & (df.KC18_MAP == 0)
    df.loc[m, ["KC18_MAT", "KC18_MAP"]] = np.nan; log["missing climate coded as zero"] = int(m.sum())
    # C:N against TOC/TN: a more than threefold disagreement marks a unit slip in one of the two entries
    r, cn = df.TOC / df.TN, df.C_N
    odd = ((r / cn > 3) | (r / cn < 1 / 3)) & r.notna() & cn.notna()
    use_r = odd & r.between(5, 100) & (cn < 5)
    use_cn = odd & ~use_r & cn.between(5, 100)
    both = odd & ~use_r & ~use_cn
    df.loc[use_r, "C_N"] = r[use_r]
    df.loc[use_cn, "TN"] = (df.TOC / cn)[use_cn]
    df.loc[both, ["TN", "C_N"]] = np.nan
    big = df.TN > 60
    df.loc[big, ["TN", "C_N"]] = np.nan                 # C:N of these records is below 4 as well
    df["C_N"] = df.C_N.where(df.C_N.between(2, 150))
    log.update({"C:N recomputed from TOC and TN": int(use_r.sum()), "TN recomputed from TOC and C:N": int(use_cn.sum()),
                "TN and C:N set missing": int(both.sum()), "TN above 60 g/kg, TN and C:N set missing": int(big.sum())})
    r = df.TOC / df.TN
    df["C_N"] = df.C_N.fillna(r.where(r.between(2, 150)))
    df["TN"] = df.TN.fillna(df.TOC / df.C_N)
    df["Soil_texture_class"] = df.Soil_texture_class.replace({"Clay Loam": "Clay loam"})
    df["Country"] = df.Country.str.strip()
    log["records"], log["studies"] = len(df), df.DOI.nunique()
    if verbose:
        for k, v in log.items():
            print(f"{k:40s}{v}")
    df.attrs["log"] = log
    return df


def site_clusters(df):
    """Studies joined whenever they share a 0.01-degree site; returns one cluster code per record."""
    key = df.LATDD.round(2).astype(str) + "_" + df.LONDD.round(2).astype(str)
    par = {d: d for d in df.DOI.unique()}

    def root(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for _, g in df.groupby(key):
        u = g.DOI.unique()
        for b in u[1:]:
            par[root(b)] = root(u[0])
    return df.DOI.map(root).astype("category").cat.codes.values, key.astype("category").cat.codes.values


def build():
    """Return (df, X, D): records, predictors, one-hot design matrix (NaN kept)."""
    df = corrected()
    df["study"] = df.DOI.astype("category").cat.codes
    df["cluster"], df["site"] = site_clusters(df)
    X = pd.DataFrame(index=df.index)
    for c in NUM_RAW:
        v = df[c].astype(float)
        if c in LOG_FEATS:
            add = 1.0 if c in ("Ammonium", "Nitrate", "Elevation", "KC18_MAP") else 0.0
            X["log_" + c] = np.log10(v.clip(lower=0) + add).replace(-np.inf, np.nan)
        else:
            X[c] = v
    X["abs_lat"] = df.LATDD.abs()
    X["depth_mid"] = (df.Top_cm + df.Bottom_cm) / 2
    X = X.drop(columns="Top_cm")
    X["log_MBC_N"] = np.log10((df.MBC / df.MBN).where(lambda s: (s > 0) & np.isfinite(s)))
    for c in CAT_FEATS:
        X[c] = pd.Categorical(df[c].astype("object").where(df[c].notna(), None)).codes.astype(int)
    D = X.copy()
    for c in CAT_FEATS:
        D = pd.concat([D.drop(columns=c), pd.get_dummies(D[c], prefix=c, dtype=float)], axis=1)
    return df, X, D


def targets(df, zero=None):
    """log10 rates; reported zeros are missing, or log10(rate + zero) if an offset is given."""
    v = df[FLUXES].values.astype(float)
    if zero is not None:
        return np.log10(v + zero)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(v > 0, np.log10(np.where(v > 0, v, 1)), np.nan)


def grouped_folds(groups, n_splits=5, seed=0):
    groups = np.asarray(groups)
    perm = np.random.RandomState(seed).permutation(np.unique(groups))
    fold = {g: i % n_splits for i, g in enumerate(perm)}
    f = np.array([fold[g] for g in groups])
    for k in range(n_splits):
        yield k, np.where(f != k)[0], np.where(f == k)[0]


def random_folds(n, n_splits=5, seed=0):
    f = np.random.RandomState(seed).permutation(n) % n_splits
    for k in range(n_splits):
        yield k, np.where(f != k)[0], np.where(f == k)[0]


def visible(f):
    v = np.ones(K, bool); v[IDX[f]] = False
    for h in HIDE.get(f, []):
        v[IDX[h]] = False
    return v


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


if __name__ == "__main__":
    df = corrected(True)
    c, s = site_clusters(df)
    print("sites", len(np.unique(s)), "clusters of studies", len(np.unique(c)))
