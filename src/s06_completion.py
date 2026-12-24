# -*- coding: utf-8 -*-
"""Complete the flux table and compare pathway ratios before and after completion.

completed_fluxes.csv   measured, zero and completed entries with the standard deviation of the prediction (log10)
filled_fluxes.csv      the completed entries only; measured rates have to be taken from the published dataset (same ID)
ratios.csv             study-weighted geometric-mean ratios by ecosystem: both fluxes quantified, zeros entered at 0.005
                       mg N kg-1 d-1, and all samples after completion (joint draws of the conditional distribution)
bias.csv               mean held-out error by ecosystem when the other fluxes are known
"""
import model as M
import numpy as np
import pandas as pd

from common import FLUXES, IDX, K, RESULTS, build

ZERO = np.log10(0.005)
RATIOS = {"GNR:INH4": ("GNR", "INH4"), "INH4:GNM": ("INH4", "GNM"), "GNR:GNM": ("GNR", "GNM"), "INO3:GNR": ("INO3", "GNR"), "DNRA:INO3": ("DNRA", "INO3")}
ECO = ["Forest", "Grassland", "Cropland"]


def close(Z, known):
    """Make nitrification equal the sum of its two parts wherever at least one of the three was completed (log10 rates, last axis = flux)."""
    g, a, h = IDX["GNR"], IDX["GNRa"], IDX["GNRh"]
    x = 10.0 ** Z; G, A, H = x[..., g].copy(), x[..., a].copy(), x[..., h].copy()
    kg, ka, kh = known[:, g], known[:, a], known[:, h]
    lo = 10.0 ** ZERO
    both = ~ka & ~kh; f = G / (A + H)                                   # both parts completed: scale them to the total
    A, H = np.where(both, A * f, A), np.where(both, H * f, H)
    H = np.where(kg & ka & ~kh, np.maximum(G - A, lo), H); A = np.where(kg & kh & ~ka, np.maximum(G - H, lo), A)
    G = np.where(~kg & (ka | kh), A + H, G)                             # total completed, a part known
    out = Z.copy(); out[..., g], out[..., a], out[..., h] = np.log10(G), np.log10(A), np.log10(H)
    return out


def main(B=500):
    df, _, _ = build()
    raw = df[FLUXES].values.astype(float); zero = raw == 0
    Y = np.load(RESULTS / "cache" / "Y.npy")
    z = np.load(RESULTS / "covariances.npz"); Sb, Se, mu = z["Sb"], z["Se"], z["mu"] + z["shift"]
    E, g, cl = Y - mu, df.study.values, df.cluster.values
    have = np.isfinite(E)
    comp, sd = np.where(have, Y, np.nan), np.zeros_like(Y)
    rng = np.random.RandomState(0)
    draws = np.repeat(comp[None].astype(np.float32), B, 0)
    for s in np.unique(g):
        loc = np.where(g == s)[0]
        ti, tk = np.where(~have[loc]); oi, ok = np.where(have[loc])
        if len(ti) == 0:
            continue
        cov = lambda i, k, j, l: Sb[np.ix_(k, l)] + (i[:, None] == j[None]) * Se[np.ix_(k, l)]
        Ctt = cov(ti, tk, ti, tk); m = np.zeros(len(ti)); V = Ctt
        if len(oi):
            Cto = cov(ti, tk, oi, ok); Coo = cov(oi, ok, oi, ok) + 1e-6 * np.eye(len(oi))
            G = np.linalg.solve(Coo, Cto.T).T
            m = G @ E[loc][oi, ok]; V = Ctt - G @ Cto.T
        p = mu[loc[ti], tk] + m
        comp[loc[ti], tk], sd[loc[ti], tk] = p, np.sqrt(np.clip(np.diag(V), 1e-9, None))
        L = np.linalg.cholesky((V + V.T) / 2 + 1e-6 * np.eye(len(ti)))
        draws[:, loc[ti], tk] = (p[:, None] + L @ rng.randn(len(ti), B)).T
    comp[zero] = ZERO; draws[:, zero] = ZERO
    known = have | zero
    comp, draws = close(comp, known), close(draws, known).astype(np.float32)
    for j in (IDX["GNR"], IDX["GNRa"], IDX["GNRh"]):
        sd[:, j] = draws[:, :, j].std(0)
    comp[zero] = np.nan
    out = pd.DataFrame(dict(ID=df.ID.values, DOI=df.DOI.values, Ecosystem=df.Ecosystem.values))
    for j, f in enumerate(FLUXES):
        out[f + "_log10"] = comp[:, j]; out[f + "_sd"] = np.where(have[:, j] | zero[:, j], np.nan, sd[:, j])
        out[f + "_status"] = np.where(zero[:, j], "reported zero", np.where(have[:, j], "measured", "completed"))
    out.to_csv(RESULTS / "completed_fluxes.csv", index=False)
    filled = out.copy()                                    # shared table: predictions only, without the published measurements
    for f in FLUXES:
        filled.loc[filled[f + "_status"] != "completed", [f + "_log10", f + "_sd"]] = np.nan
    filled.to_csv(RESULTS / "filled_fluxes.csv", index=False)
    st = pd.DataFrame({f: out[f + "_status"].value_counts() for f in FLUXES}).fillna(0).astype(int); print(st.to_string())
    st.to_csv(RESULTS / "completed_counts.csv")

    eco = df.Ecosystem.astype(str).values
    Yz = np.where(zero, ZERO, Y)
    rows = []

    def gm(v, idx, rngb, B=B):
        """Study-weighted mean of v (n or B x n) with a cluster bootstrap."""
        u, inv = np.unique(g[idx], return_inverse=True); c = np.array([cl[idx][inv == i][0] for i in range(len(u))])
        uc = np.unique(c); n = np.bincount(inv)
        V = np.atleast_2d(v)
        means = np.stack([np.bincount(inv, x[idx], len(u)) / n for x in V])
        bs = []
        for b in range(B):
            w = np.bincount(np.searchsorted(uc, rngb.choice(uc, len(uc))), minlength=len(uc))[np.searchsorted(uc, c)]
            bs.append(np.average(means[b % len(means)], weights=w) if w.sum() else np.nan)
        return means.mean(0).mean() if len(means) > 1 else means[0].mean(), np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5), len(idx), len(u)

    for nm, (u, w) in RATIOS.items():
        a, b = IDX[u], IDX[w]
        for e in ECO:
            inb = eco == e
            for how, v, sel in (("both quantified", Y[:, a] - Y[:, b], np.isfinite(Y[:, a] - Y[:, b])), ("zeros at 0.005", Yz[:, a] - Yz[:, b], np.isfinite(Yz[:, a] - Yz[:, b])),
                                ("completed", draws[:, :, a] - draws[:, :, b], np.ones(len(eco), bool)),
                                ("completed, zeros left out", draws[:, :, a] - draws[:, :, b], ~zero[:, a] & ~zero[:, b])):
                idx = np.where(inb & sel)[0]
                m, lo, hi, n, ns = gm(v, idx, np.random.RandomState(1))
                rows.append(dict(ratio=nm, ecosystem=e, estimate=how, value=10 ** m, lo=10 ** lo, hi=10 ** hi, samples=n, studies=ns))
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "ratios.csv", index=False)
    print(R.pivot_table(index=["ratio", "ecosystem"], columns="estimate", values="value", sort=False).round(2).to_string())
    med = []
    for e in ECO:
        for j, f in enumerate(FLUXES):
            i = np.where((eco == e))[0]
            med.append(dict(ecosystem=e, flux=f, samples=len(i), measured=int(have[i, j].sum()), zeros=int(zero[i, j].sum()), median_measured=10 ** np.nanmedian(Y[i, j]),
                            median_completed=10 ** np.median(np.where(zero[i, j], ZERO, comp[i, j]))))
    med = pd.DataFrame(med); med.to_csv(RESULTS / "flux_medians.csv", index=False)
    print(med.pivot(index="ecosystem", columns="flux", values="median_completed")[FLUXES].round(2).to_string())
    o = pd.read_parquet(RESULTS / "oof_main.parquet", filters=[("m", "==", 0), ("mean", "==", "cov")])
    o = o[o["info"].isin(["none", "all"])]; o["Ecosystem"] = eco[o.row]; o["err"] = o.pred - o.y
    b = o[o.Ecosystem.isin(ECO)].groupby(["info", "Ecosystem", "flux"], observed=True).agg(bias=("err", "mean"), n=("err", "size")).reset_index()
    b["flux"] = b.flux.map(dict(enumerate(FLUXES))); b["n"] //= 3
    b.to_csv(RESULTS / "bias.csv", index=False)
    print(b.pivot(index=["info", "Ecosystem"], columns="flux", values="bias")[FLUXES].round(2).to_string())


if __name__ == "__main__":
    main()
