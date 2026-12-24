# -*- coding: utf-8 -*-
"""Sensitivity to the estimation of the covariances -> results/shrinkage.csv

The off-diagonal elements of both covariance matrices are pulled towards zero by a fixed share, for all training studies,
for the reduced training sets of the learning curve and for withheld regions and ecosystems.
"""
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import model as M
from common import FLUXES, K, RESULTS, build, r2, visible

SHARE = (0, .02, .05, .1, .2, .3)
DRAWS = 3
SETS = {"25": "curve_25_r{}k*", "50": "curve_50_r{}k*", "75": "curve_75_r{}k*", "100": "main_*r{}k*", "regions": "region_*", "ecosystems": "ecosystem_*"}


def shrink(S, a):
    return (1 - a) * S + a * np.diag(np.diag(S))


def fold(path, Y, study):
    z = np.load(path); te, mu = z["te"], z["mu_cov"]; V = [np.asarray(visible(f)) for f in FLUXES]
    cov = [(a, shrink(z["Sb_cov"], a), shrink(z["Se_cov"], a)) for a in SHARE]; out = []
    for s in np.unique(study[te]):
        loc = np.where(study[te] == s)[0]; Ys = Y[te][loc]; have = np.isfinite(Ys); E = np.where(have, Ys - mu[loc], 0.)
        for k in range(K):
            rk = np.where(have[:, k])[0]
            for m in (0, 2):
                if len(rk) <= m:
                    continue
                for d in range(DRAWS if m else 1):
                    ref = np.random.RandomState(1000 * s + 10 * k + d).choice(rk, m, replace=False) if m else np.array([], int)
                    rest = np.setdiff1d(rk, ref); tgt = np.zeros_like(have); tgt[rest, k] = True
                    obs = have & V[k][None]; obs[ref, k] = True
                    for a, Sb, Se in cov:
                        q, _ = M.condition(Sb, Se, E, obs, tgt)
                        out.append(pd.DataFrame(dict(share=a, m=m, flux=FLUXES[k], y=Ys[rest, k], pred=mu[loc[rest], k] + q)))
    return pd.concat(out)


def main():
    df, _, _ = build(); Y = np.load(RESULTS / "cache" / "Y.npy"); rows = []
    with Parallel(int(os.environ.get("GROSSN_JOBS", "4"))) as pool:
        for name, pat in SETS.items():
            for rep in range(3 if "{}" in pat else 1):
                fs = sorted((RESULTS / "cache").glob(pat.format(rep) + ".npz"))
                d = pd.concat(pool(delayed(fold)(p, Y, df.study.values) for p in fs))
                for (a, m, f), g in d.groupby(["share", "m", "flux"]):
                    rows.append(dict(training=name, rep=rep, share=a, m=m, flux=f, R2=r2(g.y.values, g.pred.values)))
            print(name, flush=True)
    s = pd.DataFrame(rows).groupby(["training", "share", "m", "flux"]).R2.mean().unstack()
    s["mean7"] = s[FLUXES].mean(axis=1); s.reset_index().to_csv(RESULTS / "shrinkage.csv", index=False)
    print(s.mean7.unstack("share").round(3).to_string())


if __name__ == "__main__":
    main()
