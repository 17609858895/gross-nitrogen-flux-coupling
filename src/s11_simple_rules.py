# -*- coding: utf-8 -*-
"""Comparisons with rules that need no model, all on the folds of the main design.

simple_rules.csv       a missing flux as a constant multiple, or as a log-linear function, of one measured flux, against the coupling model
study_mean_simple.csv  mean of a study from two calibration samples alone, against the coupling model with the same two samples
label_by_approach.csv  gain from fluxes of the same and of the other 15N label, by calculation approach (four fluxes of pool dilution)
biomass_subset.csv     covariate prediction for samples with and without reported microbial biomass C
simple_rules_blocks.csv  the constant ratios in withheld regions and ecosystems, by calculation approach and by ecosystem
ammonium_turnover.csv  extractable ammonium divided by gross mineralization
zero_effect.csv        change of the completed ratios if filled values were zero as often as reported ones
"""
import numpy as np
import pandas as pd

from common import FLUXES, IDX, RESULTS, build, grouped_folds, r2

df, _, _ = build()
cl = df.cluster.values; Y = np.load(RESULTS / "cache" / "Y.npy")
ap = df.Approach.replace({"Anal Solut": "Analytical", "FLUAZ": "Other numerical", "Tietema model": "Other numerical"}).values
factor = lambda e: 10 ** np.sqrt(np.mean(np.asarray(e, float) ** 2))
NC = cl.max() + 1; W = np.stack([np.bincount(np.random.RandomState(b).randint(0, NC, NC), minlength=NC) for b in range(500)]).astype(float)


def boot(row, y, p):
    """R2 on the data and on 500 resamples of site clusters."""
    y, e2, c = y.astype(float), (y - p).astype(float) ** 2, cl[row]
    S = [np.bincount(c, v, NC) for v in (np.ones(len(y)), y, y * y, e2)]
    f = lambda w: 1 - (w @ S[3]) / (w @ S[2] - (w @ S[1]) ** 2 / (w @ S[0]))
    return np.r_[f(np.ones(NC)), f(W)]


def within(s, y, p):
    a, b = y - y.groupby(s).transform("mean"), p - p.groupby(s).transform("mean")
    return 1 - ((a - b) ** 2).sum() / (a ** 2).sum()


o = pd.read_parquet(RESULTS / "oof_main.parquet", filters=[("mean", "==", "cov"), ("m", "in", [0, 2])]).astype({"info": str})
z = o[o.m == 0]
PAIRS = (("INH4", "GNM"), ("GNRa", "GNR"), ("GNM", "INH4"), ("GNR", "GNM"), ("GNR", "INO3"), ("INO3", "GNR"), ("DNRA", "INO3"), ("GNRh", "GNR"))
fold = {}
for r in range(3):
    for k, tr, te in grouped_folds(cl, 5, r):
        fold[r, k] = (tr, te)
rows = []
for t, s in PAIRS:
    y, x = Y[:, IDX[t]], Y[:, IDX[s]]; ok = np.isfinite(y) & np.isfinite(x); P = []
    for (r, k), (tr, te) in fold.items():
        a, b = tr[ok[tr]], te[ok[te]]; q = np.polyfit(x[a], y[a], 1); c = (y[a] - x[a]).mean()
        P.append(pd.DataFrame(dict(rep=r, row=b, ratio=x[b] + c, regression=np.polyval(q, x[b]))))
    d = pd.concat(P)
    for nm, i in (("covariates", "none"), ("model_one_flux", "only " + s), ("model_all_fluxes", "all")):
        d = d.merge(z[(z["info"] == i) & (z.flux == IDX[t])][["rep", "row", "pred"]].rename(columns=dict(pred=nm)), on=["rep", "row"])
    d["y"] = y[d.row]; d["study"] = df.study.values[d.row]; B = {}
    for nm in ("covariates", "ratio", "regression", "model_one_flux", "model_all_fluxes"):
        B[nm] = boot(d.row.values, d.y.values, d[nm].values)
        rows.append(dict(target=t, measured=s, estimate=nm, samples=int(ok.sum()), studies=d.study.nunique(), constant=10 ** (y[ok] - x[ok]).mean(), R2=B[nm][0], lo=np.nanpercentile(B[nm][1:], 2.5), hi=np.nanpercentile(B[nm][1:], 97.5),
                         R2_within=np.mean([within(q.study, q.y, q[nm]) for _, q in d.groupby("rep")]), factor=factor(d.y - d[nm])))
    for nm in ("ratio", "regression"):
        e = B["model_all_fluxes"] - B[nm]; rows[-5 + ["covariates", "ratio", "regression"].index(nm)].update(model_minus_rule=e[0], diff_lo=np.nanpercentile(e[1:], 2.5), diff_hi=np.nanpercentile(e[1:], 97.5))
R = pd.DataFrame(rows); R.to_csv(RESULTS / "simple_rules.csv", index=False); print(R.round(2).to_string())
i = np.isfinite(Y[:, IDX["GNRa"]]) & np.isfinite(Y[:, IDX["GNR"]]); eco = df.Ecosystem.astype(str).values
for e in ("Forest", "Grassland", "Cropland"):
    j = i & (eco == e); d = z[(z["info"] == "all") & (z.flux == IDX["GNRa"])]; d = d[j[d.row]]
    print(e, "GNRa = GNR", round(factor(Y[j, IDX["GNRa"]] - Y[j, IDX["GNR"]]), 2), "model", round(factor(d.y - d.pred), 2), j.sum())

a = z[z["info"] == "all"]; m2 = o[(o.m == 2) & (o["info"] == "all")]; rows = []
for (r, dr, f), d in m2.groupby(["rep", "draw", "flux"], observed=True):
    q = a[(a.rep == r) & (a.flux == f)]; q = q[q.study.isin(d.study.unique()) & ~q.row.isin(d.row)]
    x = pd.DataFrame(dict(cal=q.groupby("study").y.mean(), true=d.groupby("study").y.mean(), model=d.groupby("study").pred.mean())); x["flux"] = FLUXES[int(f)]; rows.append(x)
X = pd.concat(rows)
S = pd.DataFrame([dict(flux=f, studies=q.index.nunique(), two_samples=factor(q.true - q.cal), model=factor(q.true - q.model)) for f, q in X.groupby("flux")]).set_index("flux").loc[FLUXES]
S.to_csv(RESULTS / "study_mean_simple.csv"); print(S.round(2).to_string())

rows = []; T = ("GNM", "INH4", "GNR", "INO3")
for appr in ("Analytical", "Ntrace", "all studies"):
    q = z[z.flux.isin([IDX[f] for f in T])]; q = q if appr == "all studies" else q[ap[q.row] == appr]
    V = {i: np.stack([boot(v.row.values, v.y.values, v.pred.values) for v in (q[(q["info"] == i) & (q.flux == IDX[f])] for f in T)]) for i in ("none", "same label", "other label", "all")}
    for i in ("same label", "other label", "all"):
        e = (V[i] - V["none"]).mean(0); rows.append(dict(approach=appr, fluxes_added=i, gain=e[0], lo=np.nanpercentile(e[1:], 2.5), hi=np.nanpercentile(e[1:], 97.5), **{f: v for f, v in zip(T, (V[i] - V["none"])[:, 0])}))
L = pd.DataFrame(rows); L.to_csv(RESULTS / "label_by_approach.csv", index=False); print(L.round(3).to_string())

mb = np.isfinite(df.MBC.values.astype(float)); rows = []
for f in ("GNM", "GNR", "INH4", "INO3"):
    q = z[(z["info"] == "none") & (z.flux == IDX[f])]
    for nm, s in (("reported", mb), ("not reported", ~mb)):
        v = q[s[q.row]]; b = boot(v.row.values, v.y.values, v.pred.values); rows.append(dict(flux=f, microbial_biomass_C=nm, samples=len(v) // 3, studies=v.study.nunique(), R2=b[0], lo=np.nanpercentile(b[1:], 2.5), hi=np.nanpercentile(b[1:], 97.5), factor=factor(v.y - v.pred)))
B = pd.DataFrame(rows); B.to_csv(RESULTS / "biomass_subset.csv", index=False); print(B.round(2).to_string())

# the constant ratios when whole regions or ecosystems are withheld, and by calculation approach
rows = []
reg = {}
for des in ("region", "ecosystem"):
    d = pd.read_parquet(RESULTS / f"oof_{des}.parquet", filters=[("mean", "==", "cov"), ("m", "==", 0)]).astype({"info": str, "block": str}); d = d[d["info"].isin(["none", "all"])]
    for t, s in (("INH4", "GNM"), ("GNRa", "GNR")):
        y, x = Y[:, IDX[t]], Y[:, IDX[s]]; ok = np.isfinite(y) & np.isfinite(x)
        q = d[(d.flux == IDX[t]) & ok[d.row]]; parts = []
        for b, v in q[q["info"] == "all"].groupby("block"):
            tr = ok & ~np.isin(cl, cl[v.row.unique()]); parts.append(pd.DataFrame(dict(row=v.row.values, ratio=x[v.row] + (y[tr] - x[tr]).mean())))
        P = pd.concat(parts).drop_duplicates("row").set_index("row").ratio
        for nm, p in (("covariates", q[q["info"] == "none"].set_index("row").pred), ("ratio", P), ("model_all_fluxes", q[q["info"] == "all"].set_index("row").pred)):
            r_ = p.index.values; b = boot(r_, y[r_], p.values); rows.append(dict(design="withheld " + des + "s", target=t, measured=s, estimate=nm, samples=len(p), R2=b[0], lo=np.nanpercentile(b[1:], 2.5), hi=np.nanpercentile(b[1:], 97.5), factor=factor(y[r_] - p.values)))
for t, s in (("INH4", "GNM"), ("GNRa", "GNR")):
    y, x = Y[:, IDX[t]], Y[:, IDX[s]]; ok = np.isfinite(y) & np.isfinite(x); P = []
    for (r, k), (tr, te) in fold.items():
        a_, b_ = tr[ok[tr]], te[ok[te]]; P.append(pd.DataFrame(dict(rep=r, row=b_, ratio=x[b_] + (y[a_] - x[a_]).mean())))
    d = pd.concat(P).merge(z[(z["info"] == "all") & (z.flux == IDX[t])][["rep", "row", "pred"]], on=["rep", "row"])
    d["equal"] = x[d.row]
    for lab, g_ in (("calculation: ", ap), ("ecosystem: ", eco)):
        for v in (("Analytical", "Ntrace") if g_ is ap else ("Forest", "Grassland", "Cropland")):
            q = d[g_[d.row] == v]
            for nm, c in (("ratio", "ratio"), ("equal", "equal"), ("model_all_fluxes", "pred")):
                if nm == "equal" and t != "GNRa":
                    continue
                rows.append(dict(design="new studies, " + lab + v, target=t, measured=s, estimate=nm, samples=q.row.nunique(), R2=r2(y[q.row], q[c].values), factor=factor(y[q.row] - q[c].values)))
D = pd.DataFrame(rows); D.to_csv(RESULTS / "simple_rules_blocks.csv", index=False); print(D.round(2).to_string())

# how far the completed ratios would fall if zeros were as frequent among the filled values as among the reported ones
# (each filled value is replaced by 0.005 with that probability; expected change of the study mean, equal weight per study)
raw = df[FLUXES].values.astype(float); C = pd.read_csv(RESULTS / "completed_fluxes.csv"); rows = []
for e in ("Forest", "Grassland", "Cropland"):
    i = eco == e; sh = {}
    for f in FLUXES:
        v = raw[i, IDX[f]]; share = (v == 0).sum() / (np.isfinite(v)).sum(); filled = (C[f + "_status"] == "completed").values
        change = np.where(filled, share * (np.log10(0.005) - C[f + "_log10"].values), 0.0); sh[f] = (share, pd.Series(change[i]).groupby(df.study.values[i]).mean().mean())
    for a_, b_ in (("INO3", "GNR"), ("DNRA", "INO3"), ("GNRh", "GNR")):
        rows.append(dict(ecosystem=e, ratio=f"{a_}:{b_}", zero_share_numerator=sh[a_][0], zero_share_denominator=sh[b_][0], factor=10 ** (sh[a_][1] - sh[b_][1])))
Z0 = pd.DataFrame(rows); Z0.to_csv(RESULTS / "zero_effect.csv", index=False); print(Z0.round(2).to_string())

# turnover of the extractable ammonium pool: pool divided by gross mineralization, in samples with both values
pool, gm = pd.to_numeric(df.Ammonium, errors="coerce").values, raw[:, IDX["GNM"]]; ok = np.isfinite(pool) & (pool > 0) & (gm > 0); t = pool[ok] / gm[ok]; rows = [dict(ecosystem="all", samples=int(ok.sum()), studies=df.study[ok].nunique(), median_days=np.median(t), q25=np.percentile(t, 25), q75=np.percentile(t, 75))]
for e in ("Forest", "Grassland", "Cropland"):
    v = t[eco[ok] == e]; rows.append(dict(ecosystem=e, samples=len(v), studies=df.study[ok][eco[ok] == e].nunique(), median_days=np.median(v), q25=np.percentile(v, 25), q75=np.percentile(v, 75)))
A = pd.DataFrame(rows); A.to_csv(RESULTS / "ammonium_turnover.csv", index=False); print(A.round(2).to_string())
