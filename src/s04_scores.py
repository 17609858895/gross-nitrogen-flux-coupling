# -*- coding: utf-8 -*-
"""Scores of the hold-out predictions with bootstrap intervals over site clusters.

scores.csv        R2, RMSE, coverage, interval width, within-study and study-mean R2 for every design x information
paired.csv        paired differences on identical rows
attribution.csv   covariates, other fluxes and calibration samples: gain in every order of entry
All R2 values are pooled over held-out records of one flux and then averaged over fluxes and repeats.
"""
import itertools

import numpy as np
import pandas as pd

from common import FLUXES, IDX, K, MAIN5, RESULTS, build

B = 1000
df, _, _ = build()
CL = df.cluster.values
NC = CL.max() + 1
rng = np.random.RandomState(1)
W = np.stack([np.bincount(rng.randint(0, NC, NC), minlength=NC) for _ in range(B)]).astype(float)       # bootstrap weights
SETS = {"mean7": list(range(K)), "mean5": [IDX[f] for f in MAIN5]}


def sums(d, p="pred"):
    """Sufficient statistics per (repeat, flux, cluster)."""
    y, e = d.y.values.astype(float), (d.y.values - d[p].values).astype(float)
    nr = d.rep.max() + 1
    key = (d.rep.values.astype(int) * K + d.flux.values) * NC + CL[d.row.values]
    f = lambda v: np.bincount(key, v, nr * K * NC).reshape(nr, K, NC)
    return np.stack([f(np.ones(len(d))), f(y), f(y * y), f(e * e)])


def r2_of(S, w=None):
    n, y, yy, ee = S.sum(-1) if w is None else np.einsum("srkc,bc->sbrk", S, w)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1 - ee / (yy - y * y / n)


def summary(S):
    """Point estimates and bootstrap draws per flux and for the two averages."""
    p, b = np.nanmean(r2_of(S), 0), np.nanmean(r2_of(S, W), 1)
    P = {FLUXES[k]: (p[k], b[:, k]) for k in range(K)}
    P.update({n: (p[i].mean(), b[:, i].mean(1)) for n, i in SETS.items()})
    return P


def within(d, p="pred"):
    """R2 of deviations from the study mean, and R2 of study means (studies with three or more scored samples)."""
    g = [d.rep.values, d.flux.values, d.study.values, d.draw.values]
    t = d[["y", p]].astype(float).groupby(g)
    n, my, mp = t.y.transform("size").values, t.y.transform("mean").values, t[p].transform("mean").values
    y, q = d.y.values, d[p].values
    ok = n >= 3
    key = d.rep.values * K + d.flux.values
    s = lambda v: np.bincount(key[ok], v[ok], (d.rep.max() + 1) * K).reshape(-1, K)
    w = 1 - s(((y - my) - (q - mp)) ** 2) / s((y - my) ** 2)
    m = pd.DataFrame(dict(rep=d.rep.values, k=d.flux.values, s=d.study.values, dr=d.draw.values, y=my, q=mp)).drop_duplicates(["rep", "k", "s", "dr"])
    a = m.groupby(["rep", "k"]).apply(lambda v: 1 - ((v.y - v.q) ** 2).sum() / ((v.y - v.y.mean()) ** 2).sum(), include_groups=False).unstack().reindex(columns=range(K))
    return np.nanmean(w, 0), a.mean().values


def rows_for(tag, d):
    S = summary(sums(d))
    w, m = within(d)
    e = (d.y - d.pred).abs().values
    has = np.isfinite(d.sd.values).all()
    g = pd.DataFrame(dict(k=d.flux.values, e2=e ** 2, c90=e <= 1.645 * d.sd.values, c50=e <= 0.6745 * d.sd.values, hw=1.645 * d.sd.values)).groupby("k").mean()
    out = []
    for f, (p, b) in S.items():
        r = dict(tag, flux=f, R2=p, lo=np.nanpercentile(b, 2.5), hi=np.nanpercentile(b, 97.5))
        ks = SETS.get(f, [IDX[f]] if f in IDX else None)
        ks = [k for k in ks if k in g.index]
        r.update(n=int((d.flux.isin(ks)).sum() / (d.rep.max() + 1) / (d.draw.max() + 1)), studies=d[d.flux.isin(ks)].study.nunique(),
                 RMSE=np.sqrt(g.e2[ks]).mean(), R2_within=w[ks].mean(), R2_study=m[ks].mean())
        if has:
            r.update(cover90=g.c90[ks].mean(), cover50=g.c50[ks].mean(), half90=g.hw[ks].mean())
        out.append(r)
    return out


def base_on(d0, d):
    """Predictions of d0 (no calibration samples) placed on the rows of d."""
    t = d0.set_index(["rep", "flux", "row"]).pred
    x = d[["rep", "flux", "row"]]
    return t.reindex(pd.MultiIndex.from_frame(x)).values


def main():
    O = {k: pd.read_parquet(p) for p in sorted(RESULTS.glob("oof_*.parquet")) for k in [p.stem[4:]]}
    rows = []
    for name, d in O.items():
        for (blk, mean, info, m), g in d.groupby(["block", "mean", "info", "m"], observed=True):
            if name != "main" and mean not in ("cov", "grand"):
                continue
            rows += rows_for(dict(design=name, block=blk, mean=mean, info=info, m=m), g)
        if name in ("region", "ecosystem"):              # all withheld blocks together: every record is predicted once
            for (mean, info, m), g in d[d["mean"].isin(["cov", "grand"])].groupby(["mean", "info", "m"], observed=True):
                rows += rows_for(dict(design=name, block="pooled", mean=mean, info=info, m=m), g)
        print(name, len(d), flush=True)
    s = pd.DataFrame(rows)
    s.to_csv(RESULTS / "scores.csv", index=False)

    d = O["main"]
    pick = {k: g for k, g in d.groupby(["mean", "info", "m"], observed=True)}
    # ---- fixed set of studies with at least six quantified samples, for curves against m
    n = d[(d["mean"] == "cov") & (d["info"] == "none") & (d.m == 0) & (d.rep == 0)].groupby(["study", "flux"]).size()
    big = n[n >= 6].index
    rows = []
    for (mean, info, m), g in pick.items():
        if info in ("none", "all", "reference mean", "unshrunk offset"):
            rows += rows_for(dict(mean=mean, info=info, m=m), g[pd.MultiIndex.from_frame(g[["study", "flux"]]).isin(big)])
    pd.DataFrame(rows).to_csv(RESULTS / "scores_fixed_studies.csv", index=False)

    # ---- paired differences
    def pair(name, a, b, pa="pred"):
        Sa, Sb = sums(a, pa), sums(b)
        A, Bb = summary(Sa), summary(Sb)
        return [dict(comparison=name, flux=f, R2_a=A[f][0], R2_b=Bb[f][0], gain=Bb[f][0] - A[f][0], lo=np.nanpercentile(Bb[f][1] - A[f][1], 2.5),
                     hi=np.nanpercentile(Bb[f][1] - A[f][1], 97.5), p_le0=np.nanmean(Bb[f][1] - A[f][1] <= 0)) for f in A]
    P = []
    c = lambda i, m=0, mean="cov": pick[(mean, i, m)]
    P += pair("other fluxes - covariates only", c("none"), c("all"))
    P += pair("fluxes without covariates - covariates only", c("none"), c("all", 0, "grand"))
    P += pair("ecosystem mean and fluxes - covariates only", c("none"), c("all", 0, "eco"))
    P += pair("fluxes and covariates - fluxes only", c("all", 0, "grand"), c("all"))
    P += pair("same-label fluxes - covariates only", c("none"), c("same label"))
    P += pair("other-label fluxes - covariates only", c("none"), c("other label"))
    for q in FLUXES:
        P += pair(f"only {q} - covariates only", c("none"), c("only " + q))
        P += pair(f"all other fluxes - only {q}", c("only " + q), c("all"))
    P += pair("two levels - one level", pick[("one level", "all", 0)], c("all"))
    P += pair("average mean - per-flux mean", pick[("direct", "none", 0)], c("none"))
    P += pair("average mean - pooled mean", pick[("pooled", "none", 0)], c("none"))
    for m in (0, 1, 2, 3, 5):
        P += pair(f"coupling - boosted fluxes, m={m}", pick[("booster", "all", m)], c("all", m))
        P += pair(f"pool dilution - all fluxes, m={m}", c("all", m), c("pool dilution", m)) if m else []
        if m:
            for mean, info in (("cov", "none"), ("cov", "all"), ("grand", "all"), ("grand", "none")):
                g = c(info, m, mean).copy(); g["base"] = base_on(c(info, 0, mean), g)
                P += pair(f"{mean}, {info}: m={m} - m=0", g, g, "base")
            g = c("all", m).copy(); g["base"] = base_on(c("none"), g)
            P += pair(f"fluxes and m={m} - covariates only", g, g, "base")
            g = c("none", m, "grand").copy(); g["base"] = base_on(c("none"), g)
            P += pair(f"m={m} without covariates and fluxes - covariates only", g, g, "base")
            P += pair(f"fluxes without covariates and m={m} - with covariates", c("all", m, "grand"), c("all", m))
    pd.DataFrame(P).to_csv(RESULTS / "paired.csv", index=False)

    # ---- order-dependent attribution at m = 2 (same rows throughout)
    out = []
    for m in (1, 2, 3):
        base = c("all", m)
        val = {}
        for cov, fl, ref in itertools.product((0, 1), repeat=3):
            g = c("all" if fl else "none", m if ref else 0, "cov" if cov else "grand")
            if ref:
                val[cov, fl, ref] = summary(sums(g))
            else:
                t = base.copy(); t["pred"] = base_on(g, base)
                val[cov, fl, ref] = summary(sums(t))
        for f in FLUXES + list(SETS):
            for i, nm in enumerate(("covariates", "other fluxes", "calibration samples")):
                gains, bs = [], []
                for order in itertools.permutations(range(3)):
                    st = [0, 0, 0]
                    for j in order[: order.index(i)]:
                        st[j] = 1
                    a = val[tuple(st)][f]; st[i] = 1; b = val[tuple(st)][f]
                    gains.append(b[0] - a[0]); bs.append(b[1] - a[1])
                bs = np.mean(bs, 0)
                out.append(dict(m=m, flux=f, source=nm, mean_gain=np.mean(gains), smallest=min(gains), largest=max(gains), lo=np.nanpercentile(bs, 2.5),
                                hi=np.nanpercentile(bs, 97.5), first=gains[[o[0] == i for o in itertools.permutations(range(3))].index(True)],
                                last=gains[[o[2] == i for o in itertools.permutations(range(3))].index(True)], none=val[0, 0, 0][f][0], full=val[1, 1, 1][f][0]))
    pd.DataFrame(out).to_csv(RESULTS / "attribution.csv", index=False)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(out).query("flux in ['mean7','mean5']").round(3).to_string())
    q = s[(s.design == "main") & s.flux.isin(["mean7", "mean5"])].pivot_table(index=["mean", "info", "m"], columns="flux", values=["R2", "R2_within", "R2_study", "cover90"], observed=True)
    print(q.round(3).to_string())


if __name__ == "__main__":
    main()
