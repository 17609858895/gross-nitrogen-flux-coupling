# -*- coding: utf-8 -*-
"""Predict every flux of every held-out study under different information, from the cached folds.

Information: mean model (cov, eco, grand) x visible fluxes x number of reference samples m of the target flux.
Reference draws are seeded by (repeat, study, flux, m, draw), so every comparison uses identical rows.
Output: results/oof_<design>.parquet with one row per prediction.
Usage: python s02_scenarios.py [design ...]
"""
import os
import sys
import time
import zlib

import model as M
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import FLUXES, IDX, K, LABEL, RESULTS, build, visible

CAMP = {"none": [], "GNM": ["GNM"], "GNM+GNR": ["GNM", "GNR"], "pool dilution": ["GNM", "GNR", "INH4", "INO3"], "all": FLUXES}
M_REF = (0, 1, 2, 3, 5)
DRAWS = 10


def vis_sets(f, full):
    al = visible(f)
    out = {}
    for c, fl in CAMP.items():
        if c in ("none", "all") or full:                  # the target itself and its identity partners are never visible
            v = np.zeros(K, bool); v[[IDX[x] for x in fl]] = True
            out[c] = v & al
    if full:
        out["same label"] = np.array([LABEL[x] == LABEL[f] for x in FLUXES]) & al
        out["other label"] = np.array([LABEL[x] != LABEL[f] for x in FLUXES]) & al
        for q in FLUXES:
            if al[IDX[q]]:
                out["only " + q] = np.eye(K, dtype=bool)[IDX[q]]
    return out


def fold(path, Y, study, full):
    z = np.load(path)
    te = z["te"]
    name = path.stem
    rep = int(name.split("_r")[-1].split("k")[0]) if "_r" in name and name.split("_")[0] in ("main", "study", "random", "curve", "zeros") else 0
    kinds = {k: (z["mu_" + k], z["Sb_" + k], z["Se_" + k]) for k in ("cov", "eco", "grand")}
    S = z["Sb_cov"] + z["Se_cov"]
    cols = {c: [] for c in ("mean", "info", "m", "draw", "flux", "study", "row", "y", "pred", "sd")}

    def put(mean, info, m, d, k, s, rows, y, p, sd):
        n = len(rows)
        for c, v in zip(cols, (mean, info, m, d, k, s)):
            cols[c].append(np.full(n, v, dtype=object if isinstance(v, str) else None))
        cols["row"].append(rows); cols["y"].append(y); cols["pred"].append(p); cols["sd"].append(np.broadcast_to(sd, n).astype(float))

    for s in np.unique(study[te]):
        loc = np.where(study[te] == s)[0]
        Ys = Y[te][loc]; have = np.isfinite(Ys); n = len(loc)
        for k, f in enumerate(FLUXES):
            rk = np.where(have[:, k])[0]
            if len(rk) == 0:
                continue
            sets = vis_sets(f, full)
            for m in M_REF:
                if len(rk) <= m:
                    continue
                for d in range(1 if m == 0 else DRAWS):
                    rng = np.random.RandomState(zlib.crc32(f"{rep}|{s}|{f}|{m}|{d}".encode()))
                    ref = rng.choice(rk, m, replace=False) if m else np.array([], int)
                    rest = np.setdiff1d(rk, ref)
                    tgt = np.zeros((n, K), bool); tgt[rest, k] = True
                    for kind, (mu, Sb, Se) in kinds.items():
                        E = np.where(have, Ys - mu[loc], 0.0)
                        for info, v in sets.items():
                            if kind != "cov" and info not in ("none", "all"):
                                continue
                            if m and (info.startswith("only") or info.endswith("label")):
                                continue
                            obs = have & v[None]; obs[ref, k] = True
                            q, var = M.condition(Sb, Se, E, obs, tgt)
                            put(kind, info, m, d, k, s, te[loc[rest]], Ys[rest, k], mu[loc[rest], k] + q, np.sqrt(var))
                    if m:            # reference samples used without the model
                        mu = kinds["cov"][0]
                        put("simple", "reference mean", m, d, k, s, te[loc[rest]], Ys[rest, k], np.full(len(rest), Ys[ref, k].mean()), np.nan)
                        put("simple", "unshrunk offset", m, d, k, s, te[loc[rest]], Ys[rest, k], mu[loc[rest], k] + (Ys[ref, k] - mu[loc[ref], k]).mean(), np.nan)
                    if "gb" in z.files:
                        gb = z["gb"]; r = (Ys[ref, k] - gb[loc[ref], k]).mean() if m else 0.0
                        off = m * z["gb_b"][k] / (m * z["gb_b"][k] + z["gb_e"][k]) * r
                        put("booster", "all", m, d, k, s, te[loc[rest]], Ys[rest, k], gb[loc[rest], k] + off, np.nan)
            if full:                 # same-sample coupling only (one covariance, no study level)
                o = have & visible(f)[None]; mu = kinds["cov"][0]; E = np.where(have, Ys - mu[loc], 0.0)
                p = np.zeros(len(rk)); v = np.full(len(rk), S[k, k])
                for a, i in enumerate(rk):
                    j = np.where(o[i])[0]
                    if len(j):
                        w = np.linalg.solve(S[np.ix_(j, j)] + 1e-6 * np.eye(len(j)), S[j, k])
                        p[a] = w @ E[i, j]; v[a] = S[k, k] - w @ S[j, k]
                put("one level", "all", 0, 0, k, s, te[loc[rk]], Ys[rk, k], mu[loc[rk], k] + p, np.sqrt(np.clip(v, 1e-6, None)))
                for nm in ("mu_direct", "mu_pooled"):
                    put(nm[3:], "none", 0, 0, k, s, te[loc[rk]], Ys[rk, k], z[nm][loc[rk], k], np.nan)
    d = pd.DataFrame({c: np.concatenate(v) for c, v in cols.items()})
    d["block"], d["rep"] = name.split("_")[1] if name.split("_")[0] in ("region", "ecosystem", "time", "curve") else "all", rep
    for c in ("m", "draw", "flux", "study", "row"):
        d[c] = d[c].astype(np.int32)
    for c in ("y", "pred", "sd"):
        d[c] = d[c].astype(np.float32)
    for c in ("mean", "info", "block"):
        d[c] = d[c].astype("category")
    return d


def main():
    which = sys.argv[1:] or ["main", "study", "random", "region", "ecosystem", "time", "zeros", "curve"]
    df, _, _ = build()
    for w in which:
        t = time.time()
        Y = np.load(RESULTS / "cache" / ("Y_zeros.npy" if w == "zeros" else "Y.npy"))
        files = sorted((RESULTS / "cache").glob(f"{w}_*.npz"))
        r = Parallel(int(os.environ.get("GROSSN_JOBS", "4")))(delayed(fold)(p, Y, df.study.values, w == "main") for p in files)
        d = pd.concat(r, ignore_index=True)
        for c in ("mean", "info", "block"):
            d[c] = d[c].astype("category")
        d.to_parquet(RESULTS / f"oof_{w}.parquet")
        print(w, len(files), "folds", len(d), "rows", round((time.time() - t) / 60, 1), "min", flush=True)


if __name__ == "__main__":
    main()
