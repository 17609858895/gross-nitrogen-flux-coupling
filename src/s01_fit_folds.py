# -*- coding: utf-8 -*-
"""Fit every hold-out design once and cache what the later scripts need.

Designs (results/cache/<design>_<block>.npz)
  main     5 folds x 3 repeats, studies that share a 0.01-degree site kept together (primary)
  study    5 folds, grouped by study only                 random   5 folds of random rows
  region / ecosystem   one block held out at a time       time     train <= 2015 or 2018, test later
  curve    25, 50, 75 % of the training studies (3 repeats)
  zeros    main folds, first repeat, log10(rate + 0.01) with reported zeros kept
Usage: python s01_fit_folds.py [design ...]
"""
import os
import sys
import time

import model as M
import numpy as np
from joblib import Parallel, delayed

from common import FLUXES, K, RESULTS, build, grouped_folds, random_folds, targets, visible

REGION = {"Asia": ["China", "Japan", "India", "Indonesia", "Thailand"],
          "Europe": ["UK", "Germany", "Austria", "Russia", "Sweden", "Denmark", "Belgium", "France", "Finland", "Norway", "Spain",
                     "Ireland", "Iceland", "Portugal", "Italy", "Switzerland", "Hungary", "The Netherlands", "Netherlands"],
          "North America": ["USA", "Canada", "Greenland", "Puerto Rico, USA"],
          "Oceania": ["Australia", "New Zealand", "Tasmania"],
          "Latin America and Africa": ["Ecuador", "Brazil", "Colombia", "Panama", "Chile", "Costa Rica", "Perù", "Tanzania", "Kenya"]}
ECOS = ["Forest", "Grassland", "Cropland"]


def anova(r, g):
    ok = np.isfinite(r); r, g = r[ok], g[ok]
    u, inv, n = np.unique(g, return_inverse=True, return_counts=True)
    m = np.bincount(inv, r) / n
    msb = (n * (m - r.mean()) ** 2).sum() / (len(u) - 1)
    msw = ((r - m[inv]) ** 2).sum() / (len(r) - len(u))
    n0 = (len(r) - (n ** 2).sum() / len(r)) / (len(u) - 1)
    return max((msb - msw) / n0, 1e-6), msw


def run(name, seed, tr, te, D, Y, study, groups, eco, booster):
    out = RESULTS / "cache" / f"{name}.npz"
    if out.exists():
        return name, 0
    t0 = time.time()
    inner = random_folds(len(tr), 4, seed) if name.startswith("random") else grouped_folds(groups[tr], 4, seed)
    inner = list(inner)
    mu_tr = np.full((len(tr), K), np.nan)
    for _, a, b in inner:
        mu_tr[b] = M.fit_means(D, Y, tr[a], seed)(D[tr[b]])["blend"]
    p = M.fit_means(D, Y, tr, seed)(D[te])
    E = Y[tr] - mu_tr; shift = np.nanmean(E, 0)
    Sb, Se = M.max_likelihood(E - shift, study[tr])
    res = dict(tr=tr, te=te, mu_tr=mu_tr, mu_cov=p["blend"] + shift, mu_direct=p["direct"], mu_pooled=p["pooled"], Sb_cov=Sb, Se_cov=Se)
    # controls without machine learning: one mean per flux, one mean per flux and ecosystem
    gm = np.nanmean(Y[tr], 0)
    res["mu_grand"] = np.tile(gm, (len(te), 1))
    res["Sb_grand"], res["Se_grand"] = M.max_likelihood(Y[tr] - gm, study[tr])
    tab = {e: np.where(np.isfinite(Y[tr][eco[tr] == e]).sum(0) >= 5, np.nanmean(np.vstack([Y[tr][eco[tr] == e], gm]), 0), gm) for e in np.unique(eco)}
    f = lambda i: np.array([tab[e] for e in eco[i]])
    res["mu_eco"] = f(te); res["Sb_eco"], res["Se_eco"] = M.max_likelihood(Y[tr] - f(tr), study[tr])
    if booster:                      # CatBoost that takes the other fluxes as inputs
        gb, vb, ve = np.full((len(te), K), np.nan), np.zeros(K), np.zeros(K)
        for k, fl in enumerate(FLUXES):
            hid = ~visible(fl)
            F = Y.copy(); F[:, hid] = np.nan
            A = np.hstack([D, F]); ok = np.isfinite(Y[:, k])
            r = np.full(len(tr), np.nan)
            for _, a, b in inner:
                ii = tr[a][ok[tr[a]]]
                r[b] = Y[tr[b], k] - M.catboost(seed).fit(A[ii], Y[ii, k]).predict(A[tr[b]])
            vb[k], ve[k] = anova(r, study[tr])
            ii = tr[ok[tr]]
            gb[:, k] = M.catboost(seed).fit(A[ii], Y[ii, k]).predict(A[te])
        res.update(gb=gb, gb_b=vb, gb_e=ve)
    np.savez(out, **res)
    return name, time.time() - t0


def designs(df, which):
    c, y = df.cluster.values, df.Year.values
    eco = df.Ecosystem.where(df.Ecosystem.isin(ECOS), "Other ecosystems").values
    inv = {x: r for r, xs in REGION.items() for x in xs}
    reg = df.Country.map(inv); assert reg.notna().all(), df.Country[reg.isna()].unique()
    block = lambda m: (np.where(~np.isin(c, c[m]))[0], np.where(m)[0])
    if "main" in which:
        for r in range(3):
            for k, tr, te in grouped_folds(c, 5, r):
                yield f"main_r{r}k{k}", 100 * r + k, tr, te
    if "study" in which:
        for k, tr, te in grouped_folds(df.study.values, 5, 0):
            yield f"study_r0k{k}", k, tr, te
    if "random" in which:
        for k, tr, te in random_folds(len(df), 5, 0):
            yield f"random_r0k{k}", k, tr, te
    if "region" in which:
        for i, r in enumerate(REGION):
            yield (f"region_{r}", i, *block((reg == r).values))
    if "ecosystem" in which:
        for i, e in enumerate(ECOS + ["Other ecosystems"]):
            yield (f"ecosystem_{e}", i, *block(eco == e))
    if "time" in which:
        for cut in (2015, 2018):
            tr = np.where(y <= cut)[0]
            yield f"time_{cut}", cut - 2015, tr, np.where((y > cut) & ~np.isin(c, c[tr]))[0]
    if "curve" in which:
        for r in range(3):
            for fr in (25, 50, 75):
                for k, tr, te in grouped_folds(c, 5, r):
                    u = np.unique(c[tr])
                    keep = np.random.RandomState(1000 * r + 10 * k + fr).choice(u, round(fr / 100 * len(u)), replace=False)
                    yield f"curve_{fr}_r{r}k{k}", 100 * r + k, tr[np.isin(c[tr], keep)], te
    if "zeros" in which:
        for k, tr, te in grouped_folds(c, 5, 0):
            yield f"zeros_r0k{k}", k, tr, te


def main():
    which = sys.argv[1:] or ["main", "study", "random", "region", "ecosystem", "time", "zeros", "curve"]
    df, X, D = build()
    Dv, Y, Y0 = D.values.astype(float), targets(df), targets(df, 0.01)
    (RESULTS / "cache").mkdir(exist_ok=True)
    np.save(RESULTS / "cache" / "Y.npy", Y); np.save(RESULTS / "cache" / "Y_zeros.npy", Y0)
    eco = df.Ecosystem.fillna("unknown").values
    for w in which:
        t = time.time()
        r = Parallel(int(os.environ.get("GROSSN_JOBS", "4")))(delayed(run)(n, s, tr, te, Dv, Y0 if w == "zeros" else Y, df.study.values, df.cluster.values, eco, w == "main")
                        for n, s, tr, te in list(designs(df, [w]))[::-1 if os.environ.get("GROSSN_REVERSE") else 1])   # a second process can start from the end
        print(w, len(r), "fits", round((time.time() - t) / 60, 1), "min", flush=True)


if __name__ == "__main__":
    main()
