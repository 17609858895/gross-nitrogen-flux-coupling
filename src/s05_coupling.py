# -*- coding: utf-8 -*-
"""Covariance of the flux residuals between and within studies.

Residuals: log10 rate minus the out-of-fold covariate prediction (average over the three repeats of the main design).
Intervals: 200 bootstrap samples of site clusters, each refitted by maximum likelihood from the full-data solution.
coupling_pairs.csv     correlations at both levels, their difference, partial correlation, error needed to explain them
coupling_subsets.csv   the same by tracing approach, laboratory or field incubation, and ecosystem
coupling_cross.csv     the same for forests and other ecosystems within each approach
coupling_levels.csv    share of the residual variance between studies, and among sites within studies
coupling_axes.csv      eigenvalues of the correlation matrices
coupling_sites.csv     correlations among samples of one study taken at one site
Usage: python s05_coupling.py [main] [subsets] [cross] [sites]      (all but main start from covariances.npz of main)
"""
import os
import sys

import model as M
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import FLUXES, IDX, K, LABEL, RESULTS, build

JOBS = int(os.environ.get("GROSSN_JOBS", "4"))


def oof_mean(kind="cov"):
    Y = np.load(RESULTS / "cache" / "Y.npy")
    mu = np.zeros((3, *Y.shape))
    for r in range(3):
        for k in range(5):
            z = np.load(RESULTS / "cache" / f"main_r{r}k{k}.npz")
            mu[r, z["te"]] = z["mu_" + kind]
    return Y, mu.mean(0)


def pcorr(S):
    P = np.linalg.inv(S); d = np.sqrt(np.diag(P))
    return -P / np.outer(d, d)


def fit(E, g, start=None, iters=80):
    return M.max_likelihood(E - np.nanmean(E, 0), g, iters, start)


def boot(seed, E, study, cl, start):
    u = np.unique(cl); rng = np.random.RandomState(seed)
    idx, new = [], []
    for i, c in enumerate(rng.choice(u, len(u))):
        r = np.where(cl == c)[0]; idx.append(r); new.append(study[r] + i * 10000)
    return fit(E[np.concatenate(idx)], np.concatenate(new), start, 40)


def boots(E, study, cl, start, B):
    return Parallel(JOBS)(delayed(boot)(s, E, study, cl, start) for s in range(B))


q = lambda a: np.percentile(a, [2.5, 97.5], axis=0)


def load():
    df, _, _ = build()
    Y, mu = oof_mean()
    return df, Y, Y - mu, df.study.values, df.cluster.values


def main():
    df, Y, E, g, cl = load()
    Sb, Se = fit(E, g, iters=150)
    np.savez(RESULTS / "covariances.npz", Sb=Sb, Se=Se, shift=np.nanmean(E, 0), mu=mu)
    bs = boots(E, g, cl, (Sb, Se), 200)
    Cb, Ce = np.array([M.corr(b) for b, _ in bs]), np.array([M.corr(e) for _, e in bs])
    Pb, Pe = np.array([pcorr(b) for b, _ in bs]), np.array([pcorr(e) for _, e in bs])
    ok = np.isfinite(E).astype(int); n = ok.T @ ok
    rows = []
    for a in range(K):
        for c in range(a + 1, K):
            r = dict(a=FLUXES[a], b=FLUXES[c], n=n[a, c], same_label=LABEL[FLUXES[a]] == LABEL[FLUXES[c]])
            for nm, S, bo in (("between", M.corr(Sb), Cb), ("within", M.corr(Se), Ce), ("partial_between", pcorr(Sb), Pb), ("partial_within", pcorr(Se), Pe)):
                lo, hi = q(bo[:, a, c]); r.update({nm: S[a, c], nm + "_lo": lo, nm + "_hi": hi})
            lo, hi = q(Cb[:, a, c] - Ce[:, a, c]); r.update(diff=r["between"] - r["within"], diff_lo=lo, diff_hi=hi)
            r["error_sd_needed"] = np.sqrt(max(Se[a, c], 0)); r["within_sd_a"], r["within_sd_b"] = np.sqrt(Se[a, a]), np.sqrt(Se[c, c])
            rows.append(r)
    P = pd.DataFrame(rows); P.to_csv(RESULTS / "coupling_pairs.csv", index=False)
    print(P.round(2).to_string())
    share = lambda b, e: np.diag(b) / np.diag(b + e)
    sh = q(np.array([share(b, e) for b, e in bs]))
    L = pd.DataFrame(dict(flux=FLUXES, study_share=share(Sb, Se), lo=sh[0], hi=sh[1], sd_between=np.sqrt(np.diag(Sb)), sd_within=np.sqrt(np.diag(Se))))
    # raw rates, no covariates: how much of the variance lies between studies at all
    rb, re = fit(Y, g, iters=150); L["study_share_raw"] = share(rb, re)
    for k, f in enumerate(FLUXES):
        d = pd.DataFrame(dict(e=E[:, k], s=g, i=df.site.values)).dropna()
        w = lambda by: ((d.e - d.groupby(by).e.transform("mean")) ** 2).sum() / max(len(d) - d.groupby(by).ngroups, 1)
        L.loc[k, "site_share_of_within"] = 1 - w(["s", "i"]) / w(["s"])
    L.to_csv(RESULTS / "coupling_levels.csv", index=False); print(L.round(2).to_string())
    ev = lambda S: np.linalg.eigvalsh(M.corr(S))[::-1] / K
    eb, ee = q(np.array([ev(b) for b, _ in bs])), q(np.array([ev(e) for _, e in bs]))
    pd.DataFrame(dict(axis=range(1, K + 1), between=ev(Sb), between_lo=eb[0], between_hi=eb[1], within=ev(Se), within_lo=ee[0], within_hi=ee[1])).to_csv(RESULTS / "coupling_axes.csv", index=False)


def cross():
    """Ecosystem and calculation approach are confounded in the compilation, so the subsets are also crossed."""
    subsets(crossed=True)


def subsets(crossed=False):
    df, Y, E, g, cl = load()
    z = np.load(RESULTS / "covariances.npz"); Sb, Se = z["Sb"], z["Se"]
    four = [IDX[f] for f in ("GNM", "GNR", "INH4", "INO3")]
    sub = {("approach", "Analytical"): df.Approach == "Anal Solut", ("approach", "Ntrace"): df.Approach == "Ntrace",
           ("incubation", "Laboratory"): df.Study_type == "Laboratory", ("incubation", "In situ"): df.Study_type != "Laboratory"}
    sub.update({("ecosystem", e): df.Ecosystem == e for e in ("Forest", "Grassland", "Cropland")})
    if crossed:
        an, nt, fo = df.Approach == "Anal Solut", df.Approach == "Ntrace", df.Ecosystem == "Forest"
        sub = {("ecosystem and approach", n): m for n, m in (("Forest, analytical", fo & an), ("Forest, Ntrace", fo & nt), ("Other ecosystems, analytical", ~fo & an), ("Other ecosystems, Ntrace", ~fo & nt))}
    rows = []
    for (kind, nm), m in sub.items():
        m = np.asarray(m, bool); Es = E[m].copy()
        Es[:, [k for k in range(K) if k not in four]] = np.nan
        Es[:, four] -= np.nanmean(Es[:, four], 0)
        b, e = M.max_likelihood(Es, g[m], 100, (Sb, Se))
        bb = Parallel(JOBS)(delayed(sub_boot)(s, Es, g[m], cl[m], (b, e)) for s in range(200))
        cb, ce = np.array([M.corr(x) for x, _ in bb]), np.array([M.corr(x) for _, x in bb])
        for i in range(4):
            for j in range(i + 1, 4):
                x, y = four[i], four[j]
                rows.append(dict(kind=kind, subset=nm, a=FLUXES[x], b=FLUXES[y], samples=int(m.sum()), studies=len(np.unique(g[m])), pairs=int((np.isfinite(Es[:, x]) & np.isfinite(Es[:, y])).sum()),
                                 within=M.corr(e)[x, y], within_lo=q(ce[:, x, y])[0], within_hi=q(ce[:, x, y])[1],
                                 between=M.corr(b)[x, y], between_lo=q(cb[:, x, y])[0], between_hi=q(cb[:, x, y])[1],
                                 diff=M.corr(b)[x, y] - M.corr(e)[x, y], diff_lo=q(cb[:, x, y] - ce[:, x, y])[0], diff_hi=q(cb[:, x, y] - ce[:, x, y])[1]))
    S = pd.DataFrame(rows); S.to_csv(RESULTS / ("coupling_cross.csv" if crossed else "coupling_subsets.csv"), index=False); print(S.round(2).to_string())


def sub_boot(seed, E, study, cl, start):
    u = np.unique(cl); rng = np.random.RandomState(seed)
    idx, new = [], []
    for i, c in enumerate(rng.choice(u, len(u))):
        r = np.where(cl == c)[0]; idx.append(r); new.append(study[r] + i * 10000)
    return M.max_likelihood(E[np.concatenate(idx)], np.concatenate(new), 40, start)


def sites():
    """The group effect is given to every combination of study and site, so that the residual level compares samples of one site only."""
    df, Y, E, g, cl = load()
    z = np.load(RESULTS / "covariances.npz")
    h = df.groupby(["study", "site"]).ngroup().values
    _, e = fit(E, h, (z["Sb"], z["Se"]), 150)
    ce = np.array([M.corr(x) for _, x in boots(E, h, cl, (z["Sb"], z["Se"]), 200)])
    w = M.corr(z["Se"]); ok = np.isfinite(E); rows = []
    for a in range(K):
        for c in range(a + 1, K):
            both = ok[:, a] & ok[:, c]; n = np.bincount(h[both])
            rows.append(dict(a=FLUXES[a], b=FLUXES[c], samples=int(n[n > 1].sum()), sites=int((n > 1).sum()), within_study=w[a, c],
                             within_site=M.corr(e)[a, c], lo=q(ce[:, a, c])[0], hi=q(ce[:, a, c])[1]))
    S = pd.DataFrame(rows); S.to_csv(RESULTS / "coupling_sites.csv", index=False); print(S.round(2).to_string())


if __name__ == "__main__":
    for f in sys.argv[1:] or ["main", "subsets", "cross", "sites"]:
        globals()[f]()
