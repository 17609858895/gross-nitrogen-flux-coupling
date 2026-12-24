# -*- coding: utf-8 -*-
"""Predict unmeasured gross N fluxes of a new study from the fluxes that it measured (Eq. 2 of the paper).

Only numpy and pandas are needed. The means are global means per flux (results/coupling_global_mean.csv); if covariate
means are available, pass them as `mu` together with the matrices in results/covariances.npz.
"""
from pathlib import Path

import numpy as np
import pandas as pd

FLUXES = ["GNM", "GNR", "GNRa", "GNRh", "INH4", "INO3", "DNRA"]


def predict(rates, mu, Sb, Se):
    """rates: samples x 7 fluxes in mg N kg-1 d-1, NaN where not measured. Returns predictions and 90 % limits."""
    y = np.log10(np.asarray(rates, float)); n, K = y.shape
    mu = np.broadcast_to(mu, y.shape)
    i, k = [a.ravel() for a in np.meshgrid(np.arange(n), np.arange(K), indexing="ij")]
    C = Sb[np.ix_(k, k)] + (i[:, None] == i[None]) * Se[np.ix_(k, k)]
    o = np.isfinite(y).ravel(); t = ~o
    G = np.linalg.solve(C[np.ix_(o, o)] + 1e-6 * np.eye(o.sum()), C[np.ix_(o, t)]).T
    p, s = y.ravel().copy(), np.zeros(n * K)
    p[t] = mu.ravel()[t] + G @ (y.ravel()[o] - mu.ravel()[o])
    s[t] = np.sqrt(np.diag(C[np.ix_(t, t)] - G @ C[np.ix_(o, t)]))
    return [10 ** v.reshape(n, K) for v in (p, p - 1.645 * s, p + 1.645 * s)]


if __name__ == "__main__":
    d = pd.read_csv(Path(__file__).resolve().parents[1] / "results" / "coupling_global_mean.csv", index_col=0)
    mu = d.loc["mean"].values
    Sb, Se = d.loc[["between " + f for f in FLUXES]].values, d.loc[["within " + f for f in FLUXES]].values
    x = np.nan
    study = [[4.1, 1.9, x, x, 3.2, 0.6, 0.12],        # two samples with full tracing
             [2.6, 1.1, x, x, 2.2, 0.4, 0.07],
             [6.0, 2.4, x, x, x, x, x],                # the other samples with mineralization and nitrification only
             [1.8, 0.7, x, x, x, x, x]]
    est, lo, hi = predict(study, mu, Sb, Se)
    for name, v in (("estimate", est), ("lower 90 % limit", lo), ("upper 90 % limit", hi)):
        print(name); print(pd.DataFrame(v, columns=FLUXES).round(2).to_string())
