# -*- coding: utf-8 -*-
"""Checks that need no new fits.

information.csv       share of the residual variance of an unmeasured flux that other fluxes remove, from the covariances alone
                      (study with five samples, every listed flux measured in all of them)
information_seen.csv  held-out gain in R2 of a single flux on the records of studies that reported it
by_approach.csv       held-out error by the way the rates were calculated
ratio_bias.csv        ratios after completion with and without the mean held-out error of each ecosystem removed
heterotrophic.csv     share of heterotrophic nitrification in samples where it was measured
measured_pairs.csv    correlations of the measured rates themselves, before the covariate prediction is subtracted
study_mean_error.csv  typical error (factor) of predicted study means in new studies
mineral_n.csv         correlation of fluxes with extractable mineral N among the samples of a study
"""
import numpy as np
import pandas as pd

import model as M
from common import FLUXES, IDX, K, RESULTS, build, r2, visible

df, _, _ = build()
g, cl, eco = df.study.values, df.cluster.values, df.Ecosystem.astype(str).values
z = np.load(RESULTS / "covariances.npz"); Sb, Se = z["Sb"], z["Se"]
Y = np.load(RESULTS / "cache" / "Y.npy"); raw = df[FLUXES].values.astype(float); zero = raw == 0
ECO = ["Forest", "Grassland", "Cropland"]


def removed(k, obs, n=5, m=0):
    """Variance removed for flux k in sample 0 of n; obs measured in all samples, k itself in the last m."""
    i = np.repeat(np.arange(n), len(obs)); l = np.tile(obs, n).astype(int)
    if m:
        i, l = np.r_[i, np.arange(n - m, n)], np.r_[l, np.full(m, k)]
    C = Sb[np.ix_(l, l)] + (i[:, None] == i[None]) * Se[np.ix_(l, l)]
    c = Sb[k, l] + (i == 0) * Se[k, l]
    return c @ np.linalg.solve(C + 1e-9 * np.eye(len(l)), c) / (Sb[k, k] + Se[k, k])


rows = []
for k, f in enumerate(FLUXES):
    vis = np.where(visible(f))[0]
    sets = {FLUXES[j]: [j] for j in vis}
    sets["GNM+GNR"] = [j for j in (IDX["GNM"], IDX["GNR"]) if j in vis]
    sets["GNM+GNR+INO3"] = [j for j in (IDX["GNM"], IDX["GNR"], IDX["INO3"]) if j in vis]
    sets["all"] = list(vis)
    for nm, o in sets.items():
        for m in (0, 2):
            rows.append(dict(target=f, measured=nm, m=m, removed=removed(k, np.array(o), 5 + m, m)))
I = pd.DataFrame(rows); I.to_csv(RESULTS / "information.csv", index=False)
for m in (0, 2):
    print("variance removed, m =", m); print(I[I.m == m].pivot(index="measured", columns="target", values="removed")[FLUXES].round(2).to_string())

o = pd.read_parquet(RESULTS / "oof_main.parquet", filters=[("m", "==", 0), ("mean", "==", "cov")])
pk = {i: d.set_index(["rep", "flux", "row"]).sort_index() for i, d in o.groupby("info", observed=True)}
have = np.isfinite(Y)
seen = np.stack([np.bincount(g, have[:, j], g.max() + 1)[g] > 0 for j in range(K)], 1)           # flux j reported anywhere in the study
rng = np.random.RandomState(1); NC = cl.max() + 1
W = np.stack([np.bincount(rng.randint(0, NC, NC), minlength=NC) for _ in range(500)]).astype(float)


def boot_r2(d, p):
    e2, y, c = (d.y - d[p]).values.astype(float) ** 2, d.y.values.astype(float), cl[d.index.get_level_values("row")]
    S = [np.bincount(c, v, NC) for v in (np.ones(len(d)), y, y * y, e2)]
    f = lambda w: 1 - (w @ S[3]) / (w @ S[2] - (w @ S[1]) ** 2 / (w @ S[0]))
    return f(np.ones(NC)), f(W)


rows = []
for k, f in enumerate(FLUXES):
    for q in FLUXES:
        if "only " + q not in pk or q == f or not visible(f)[IDX[q]]:
            continue
        a, b = pk["none"].xs(k, level="flux"), pk["only " + q].xs(k, level="flux")
        ok = seen[a.index.get_level_values("row"), IDX[q]]
        a, b = a[ok].copy(), b[ok].copy(); (pa, ba), (pb, bb) = boot_r2(a, "pred"), boot_r2(b, "pred")
        rows.append(dict(target=f, measured=q, records=int(ok.sum() / 3), studies=a.study.nunique(), R2_covariates=pa, R2_with=pb, gain=pb - pa,
                         lo=np.nanpercentile(bb - ba, 2.5), hi=np.nanpercentile(bb - ba, 97.5)))
S = pd.DataFrame(rows); S.to_csv(RESULTS / "information_seen.csv", index=False); print(S.round(2).to_string())

ap = df.Approach.replace({"Anal Solut": "Analytical", "FLUAZ": "Other numerical", "Tietema model": "Other numerical"}).values
rows = []
for info in ("none", "all"):
    d = pk[info].reset_index(); d["ap"] = ap[d.row]
    for (a, k), v in d.groupby(["ap", "flux"]):
        e = (v.pred - v.y).values; n = len(v) // 3
        rows.append(dict(info=info, approach=a, flux=FLUXES[k], records=n, studies=v.study.nunique(), bias=e.mean(), RMSE=np.sqrt((e ** 2).mean()), R2=r2(v.y, v.pred) if n > 20 else np.nan))
A = pd.DataFrame(rows); A.to_csv(RESULTS / "by_approach.csv", index=False); print(A.round(2).to_string())

# ---- ratios with the mean held-out error removed from the completed entries
C = pd.read_csv(RESULTS / "completed_fluxes.csv"); B = pd.read_csv(RESULTS / "bias.csv").query("info=='all'").set_index(["Ecosystem", "flux"]).bias
Z = C[[f + "_log10" for f in FLUXES]].values.copy(); Z[zero] = np.log10(0.005); T = Z.copy()
for j, f in enumerate(FLUXES):
    for e in ECO:
        i = (eco == e) & (C[f + "_status"] == "completed").values; T[i, j] -= B[e, f]
rows = []
for a, b in (("GNR", "INH4"), ("INO3", "GNR"), ("DNRA", "INO3")):
    for e in ECO:
        i = eco == e; f = lambda Q: 10 ** pd.Series(Q[i, IDX[a]] - Q[i, IDX[b]]).groupby(g[i]).mean().mean()
        rows.append(dict(ratio=f"{a}:{b}", ecosystem=e, completed=f(Z), bias_removed=f(T)))
R = pd.DataFrame(rows); R.to_csv(RESULTS / "ratio_bias.csv", index=False); print(R.round(2).to_string())

rows = []
for e in ECO:
    for nm, H in (("quantified or zero", np.isfinite(raw[:, IDX["GNRh"]]) & (raw[:, IDX["GNR"]] > 0)), ("completed", np.ones(len(df), bool))):
        i = (eco == e) & H
        v = raw[i, IDX["GNRh"]] / raw[i, IDX["GNR"]] if nm != "completed" else 10 ** (Z[i, IDX["GNRh"]] - Z[i, IDX["GNR"]])
        c = cl[i]; u = np.unique(c); idx = {x: np.where(c == x)[0] for x in u}; r = np.random.RandomState(1)
        bs = [np.median(v[np.concatenate([idx[x] for x in r.choice(u, len(u))])]) for _ in range(500)]
        rows.append(dict(ecosystem=e, estimate=nm, samples=len(v), studies=len(np.unique(g[i])), median_share=np.median(v), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
H = pd.DataFrame(rows); H.to_csv(RESULTS / "heterotrophic.csv", index=False); print(H.round(2).to_string())


def among_samples(a, b, B=500):
    """Correlation of deviations from the study mean, with a cluster bootstrap."""
    d = pd.DataFrame(dict(a=a, b=b, g=g, c=cl)).dropna(); d = d[d.groupby("g").a.transform("size") > 1]
    x, y = (d.a - d.groupby("g").a.transform("mean")).values, (d.b - d.groupby("g").b.transform("mean")).values
    u = d.c.unique(); idx = {k: np.where(d.c.values == k)[0] for k in u}; r = np.random.RandomState(0); f = lambda i: np.corrcoef(x[i], y[i])[0, 1]
    bs = [f(np.concatenate([idx[k] for k in r.choice(u, len(u))])) for _ in range(B)]
    return dict(samples=len(d), studies=d.g.nunique(), r=f(np.arange(len(d))), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5))


E = Y - z["mu"] - z["shift"]; rows = []
for f in ("GNM", "GNR", "INH4", "INO3", "DNRA"):
    for c in ("Ammonium", "Nitrate"):
        v = np.log10(df[c].clip(lower=0) + 1).values
        for nm, Q in (("measured", Y), ("after subtraction of the covariate prediction", E)):
            rows.append(dict(flux=f, pool=c.lower(), rate=nm, **among_samples(v, Q[:, IDX[f]])))
N = pd.DataFrame(rows); N.to_csv(RESULTS / "mineral_n.csv", index=False); print(N.round(2).to_string())

G = pd.read_csv(RESULTS / "coupling_global_mean.csv", index_col=0)   # covariances when one mean per flux replaces the covariates
rows = []
for i, a in enumerate(FLUXES):
    for b in FLUXES[i + 1:]:
        q = among_samples(Y[:, IDX[a]], Y[:, IDX[b]], 1000); c = lambda lv: G.loc[f"{lv} {a}", b] / np.sqrt(G.loc[f"{lv} {a}", a] * G.loc[f"{lv} {b}", b])
        rows.append(dict(a=a, b=b, samples=q["samples"], studies=q["studies"], within=q["r"], within_lo=q["lo"], within_hi=q["hi"], within_model=c("within"), between_model=c("between")))
P = pd.DataFrame(rows); P.to_csv(RESULTS / "measured_pairs.csv", index=False); print(P.round(2).to_string())

# error of the predicted mean of a study: samples not used for calibration, same samples and draws for every set of information
o = pd.read_parquet(RESULTS / "oof_main.parquet", filters=[("mean", "==", "cov")], columns=["info", "m", "rep", "draw", "flux", "study", "row", "y", "pred"])
o = o[(o.m.isin([0, 2])) & o["info"].isin(["none", "GNM+GNR", "all"])].astype({"info": str}); key = ["rep", "flux", "row"]
ref = o[(o.m == 2) & (o["info"] == "all")][["rep", "draw", "flux", "study", "row", "y"]]; rows = []
for i, nm in (("none", "covariates"), ("GNM+GNR", "covariates + GNM and GNR"), ("all", "covariates + other fluxes")):
    for m in (0, 2):
        d = o[(o["info"] == i) & (o.m == m)]
        q = ref.merge(d[key + ["pred"]], on=key) if m == 0 else ref.merge(d[key + ["draw", "pred"]], on=key + ["draw"]); assert len(q) == len(ref)
        e = (q.y - q.pred).groupby([q.rep, q.draw, q.flux, q.study], observed=True).mean()
        for f, v in e.groupby(level=2, observed=True):
            k = f if isinstance(f, str) else FLUXES[int(f)]; rows.append(dict(information=nm + (", 2 calibration samples" if m else ""), flux=k, studies=v.index.get_level_values(3).nunique(), factor=10 ** np.sqrt((v ** 2).mean())))
SM = pd.DataFrame(rows); SM.to_csv(RESULTS / "study_mean_error.csv", index=False); print(SM.pivot(index="information", columns="flux", values="factor")[FLUXES].round(2).to_string()); print(SM.groupby("flux").studies.first().to_dict())
