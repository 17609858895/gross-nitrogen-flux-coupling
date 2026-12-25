# -*- coding: utf-8 -*-
"""Supplementary figures. Usage: python figS.py [numbers]"""
from figkit import *

setup()
K = len(FLUXES)
TEX = [FLUX_TEX[f] for f in FLUXES]
INFO = (("Covariates", "cov", "none", 0, ROLE["cov"], "o"), ("+ other fluxes", "cov", "all", 0, ROLE["flux"], "s"), ("+ 2 calibration samples", "cov", "all", 2, ROLE["both"], "D"))


def scores():
    return pd.read_csv(res("scores.csv"))


def oof(cols=("mean", "info", "m", "flux", "rep", "row", "study", "y", "pred", "sd"), design="main"):
    d = pd.read_parquet(res(f"oof_{design}.parquet"), columns=list(cols), filters=[("mean", "==", "cov"), ("m", "in", [0, 2])])
    return d


def fig_grid(height, nr, nc, **kw):
    """Canvas at text width; one unit of height is about 12 mm in print."""
    f = publication_figure((MAIN_W, height)); return f, f.add_gridspec(nr, nc, left=.03, right=.992, bottom=.03, top=.97, **kw)


def s1():
    df, X, Y, Z = load_base(); fig, G = fig_grid(11.2, 2, 1, hspace=.12, height_ratios=[1, 1.12]); H = G[1].subgridspec(1, 2, wspace=.12)

    def a(fig, ss):
        ax = fig.add_subplot(ss)
        hb = ax.hexbin(df.KC18_MAT, df.KC18_MAP, gridsize=(30, 11), cmap=SEQ_BLUE, mincnt=1, bins="log", linewidths=0); hb.set_gid("numeric_map")
        m = df.DNRA.notna(); ax.scatter(df.KC18_MAT[m], df.KC18_MAP[m], s=30, color=FLUX_COL["DNRA"], edgecolors=INK, linewidths=.7, zorder=3, label="DNRA reported")
        ax_style(ax, "Mean annual temperature (°C)", "Annual precipitation (mm)", n=0); ax.set_xticks([-10, 0, 10, 20, 30]); ax.set_yticks([0, 1000, 2000, 3000]); ax.legend(loc="upper left", fontsize=FS, handletextpad=.2, borderaxespad=.1)
        line_colorbar(fig, ax, hb, "Samples per hexagon", 1, f"{hb.get_array().max():.0f}", y=.80, x=.265, w=.12, h=.05)

    def ident(x, y, xl, yl, c):
        def f(fig, ss):
            ax = fig.add_subplot(ss); m = (x > 0) & (y > 0); ax.plot([-2.3, 2.6], [-2.3, 2.6], color=INK, lw=1.1, ls="--", zorder=1)
            ax.scatter(np.log10(x[m]), np.log10(y[m]), s=34, facecolors="none", edgecolors=c, linewidths=1.3, zorder=3)
            ax.set_xlim(-2.3, 2.6); ax.set_ylim(-2.3, 2.6); ax_style(ax, xl, yl, n=0); ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_yticks([-2, -1, 0, 1, 2])
            txt(ax, .05, .95, f"n = {m.sum()}\n{np.mean(np.abs(x[m] - y[m]) < .011):.0%} equal to 0.01", transform=ax.transAxes, va="top")
        return f
    draw_panel(fig, G[0], "a", a)
    draw_panel(fig, H[0], "b", ident(df.GNRa + df.GNRh, df.GNR, "log$_{10}$ (GNR$_a$ + GNR$_h$)", "log$_{10}$ GNR", PAL[1]))
    draw_panel(fig, H[1], "c", ident(df.INH4 + df.INO3, df.INN, "log$_{10}$ (I$_{NH4}$ + I$_{NO3}$)", "log$_{10}$ total immobilization", PAL[0]))
    save(fig, "Fig_S01", main=True)


def s2():
    B = pd.read_csv(res("benchmark_algorithms.csv")); P = B.pivot_table(index=["scheme", "model"], columns="flux", values="R2")[FLUXES]; P["Mean"] = P.mean(axis=1)
    o = P.loc["new study"].Mean.sort_values(ascending=False).index; fig, G = fig_grid(11.6, 1, 1)

    def d(fig, ss):
        g = ss.subgridspec(1, 2, wspace=.03)
        for k, (sc, t) in enumerate((("new study", "New studies"), ("random rows", "Random samples"))):
            ax = fig.add_subplot(g[k]); im = annot_heatmap(ax, P.loc[sc].loc[o].values, DIV_CMAP, -.7, .7, rows=list(o) if k == 0 else [""] * len(o), cols=TEX + ["Mean"], dense=True)
            ax.set_title(t, fontsize=FS, color=INK, pad=6); ax.axvline(6.5, color="white", lw=5)
            if k:
                ax.tick_params(left=False); line_colorbar(fig, ax, im, "R², covariates only", "−0.7", "0.7", y=-.075, x=.62, w=.28, h=.022)
    draw_panel(fig, G[0], "a", d); save(fig, "Fig_S02", letters=False, main=True)


def s3():
    BLOCKS = [("New studies", "main", "all"), ("After 2015", "time", "2015"), ("After 2018", "time", "2018")] + [(r, "region", b) for r, b in (("Asia", "Asia"), ("Europe", "Europe"), ("North America", "North America"), ("Oceania", "Oceania"), ("Latin Am., Africa", "Latin America and Africa"))] \
        + [(e, "ecosystem", e) for e in ("Forest", "Grassland", "Cropland", "Other ecosystems")]
    S = scores(); fig, G = fig_grid(13.4, 1, 1); lim = .8

    def d(fig, ss):
        g = ss.subgridspec(3, 1, hspace=.14)
        for k, (lab, mean, info, m, _, _) in enumerate(INFO):
            q = S[(S["mean"] == mean) & (S["info"] == info) & (S.m == m)]; q = q.assign(b=q.block.astype(str)).set_index(["design", "b", "flux"])
            M = np.array([[q.R2.get((b[1], b[2], f), np.nan) if q.n.get((b[1], b[2], f), 0) >= 30 and q.studies.get((b[1], b[2], f), 0) >= 5 else np.nan for b in BLOCKS] for f in FLUXES])
            ax = fig.add_subplot(g[k]); im = annot_heatmap(ax, M, DIV_CMAP, -lim, lim, rows=TEX, cols=[b[0] for b in BLOCKS] if k == 2 else [""] * len(BLOCKS), na="–"); ax.set_title(lab, fontsize=FS, color=INK, pad=6)
            for v in (.5, 2.5, 7.5):
                ax.axvline(v, color="white", lw=6)
            if k < 2:
                ax.tick_params(bottom=False)
            else:
                ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor"); line_colorbar(fig, ax, im, "R² in the held-out block", "−0.8", "0.8", y=-.56, x=.76, w=.16, h=.075)
    draw_panel(fig, G[0], "a", d); save(fig, "Fig_S03", letters=False, main=True)


def s4():
    S = scores(); S = S[(S.design == "main") & (S.m == 0)].set_index(["mean", "info", "flux"]).R2; I = pd.read_csv(res("benchmark_imputers.csv")).set_index(["method", "flux"]).R2
    rows = [("Covariates only\n(reference)", [S["cov", "none", f] for f in FLUXES])] + [(l, [I[n, f] for f in FLUXES]) for n, l in
            (("K nearest neighbours", "K nearest neighbours"), ("Chained random forest, raw scale", "Chained random forest,\nraw scale"), ("Linear chained equations", "Linear chained\nequations"), ("Chained random forest, log scale", "Chained random forest,\nlog scale"))]
    rows += [("CatBoost with the other\nfluxes as inputs", [S["booster", "all", f] for f in FLUXES]), ("No study effects\n(same sample only)", [S["one level", "all", f] for f in FLUXES]),
             ("Two-level coupling\nmodel", [S["cov", "all", f] for f in FLUXES])]
    fig, G = fig_grid(8.6, 1, 1)

    def d(fig, ss):
        ax = fig.add_subplot(ss); y = np.arange(len(rows))[::-1]
        for yy, (n, v) in zip(y, rows):
            ax.hlines(yy, min(v), max(v), color=COAST, lw=2, zorder=1)
            for f, x in zip(FLUXES, v):
                ax.scatter(x, yy, s=100, color=FLUX_COL[f], edgecolors=INK, linewidths=.9, zorder=3, label=FLUX_TEX[f] if yy == 0 else None)
            ax.plot([np.mean(v)] * 2, [yy - .3, yy + .3], color=INK, lw=3, zorder=4); txt(ax, .93, yy, cell_text(np.mean(v)), va="center", ha="center")
        txt(ax, .93, len(rows) - .5, "mean", ha="center", va="bottom"); ax.axvline(0, color=MUTED, lw=1, ls="--", zorder=0)
        ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(-.6, len(rows) - .4); lo = min(min(v) for _, v in rows); ax.set_xlim(min(-.06, lo - .05), .98)
        ax_style(ax, "R² in new studies, other fluxes known", None, n=0); ax.set_xticks([0, .2, .4, .6, .8]); trim_xaxis(ax, .84)
        outside_legend(ax, above=False, pad_pt=50, ncol=7, handletextpad=.1, columnspacing=.9)
    draw_panel(fig, G[0], "a", d); save(fig, "Fig_S04", letters=False, main=True)


ORDER = ["GNM", "INH4", "GNR", "GNRa", "GNRh", "INO3", "DNRA"]


def s5():
    S = pd.read_csv(res("shrinkage.csv")); fig, G = fig_grid(6.8, 1, 2, wspace=.09)
    names = (("25", "25% of studies", PAL[1], "o"), ("50", "50%", PAL[3], "s"), ("75", "75%", PAL[4], "D"), ("100", "all studies", ROLE["both"], "^"), ("regions", "withheld regions", ROLE["random"], "v"), ("ecosystems", "withheld ecosystems", FLUX_COL["INH4"], "P"))
    for k, (m, t) in enumerate(((0, "+ other fluxes"), (2, "+ 2 calibration samples"))):
        def d(fig, ss, k=k, m=m, t=t):
            ax = fig.add_subplot(ss)
            for key, lab, c, mk in names:
                q = S[(S.training.astype(str) == key) & (S.m == m)].sort_values("share")
                ax.plot(q["share"] * 100, q.mean7, color=c, lw=2.4, marker=mk, ms=8, mec=INK, mew=.9, label=lab)
            ax.axhline(0, color=MUTED, lw=1, ls="--", zorder=0); ax.set_ylim(-.55, .68); ax_style(ax, "Shrinkage of the covariances (%)", "Mean R² over the seven fluxes" if k == 0 else None, n=0)
            ax.set_xticks([0, 10, 20, 30]); ax.set_yticks([-.4, -.2, 0, .2, .4, .6]); ax.tick_params(labelleft=k == 0); txt(ax, .5, 1.01, t, transform=ax.transAxes, ha="center", va="bottom")
        draw_panel(fig, G[k], "ab"[k], d)
    shared_legend(fig, fig.axes[0], ncol=3, handletextpad=.3, handlelength=1.4, columnspacing=1.2); save(fig, "Fig_S05", main=True)


def s6():
    S = scores(); fig, G = fig_grid(6.4, 1, 3, wspace=.09, width_ratios=[1.21, 1, 1])
    for k, (lab, mean, info, m, _, _) in enumerate(INFO):
        def d(fig, ss, k=k, lab=lab, mean=mean, info=info, m=m):
            ax = fig.add_subplot(ss); fl = (["mean7"] + FLUXES)[::-1]; y = np.arange(8); v = []
            for des, c, mk, l in (("main", PAL[3], "o", "Quantified rates"), ("zeros", PAL[4], "D", "Zeros kept, log$_{10}$(rate + 0.01)")):
                q = S[(S.design == des) & (S["mean"] == mean) & (S["info"] == info) & (S.m == m)].set_index("flux").R2.loc[fl].values; v.append(q)
                ax.scatter(q, y, s=95, color=c, marker=mk, edgecolors=INK, linewidths=.9, zorder=3, label=l)
            ax.hlines(y, np.minimum(*v), np.maximum(*v), color=COAST, lw=2, zorder=1); ax.set_yticks(y); ax.set_yticklabels([FLUX_TEX.get(f, "Mean") for f in fl] if k == 0 else [""] * 8)
            ax.set_xlim(-.05, 1); ax.set_ylim(-.6, 7.6); ax.axhline(6.5, color=RULE, lw=1); ax_style(ax, "R² in new studies", None, n=0); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["0", "", "0.5", "", "1"]); txt(ax, .5, 1.01, lab, transform=ax.transAxes, ha="center", va="bottom")
        draw_panel(fig, G[k], "abc"[k], d)
    shared_legend(fig, fig.axes[0], ncol=2, handletextpad=.1, columnspacing=1); save(fig, "Fig_S06", main=True)


def s7():
    F = pd.read_csv(res("scores_fixed_studies.csv")); A = pd.read_csv(res("study_mean_error.csv")).set_index(["information", "flux"]).factor; B = pd.read_csv(res("study_mean_simple.csv")).set_index("flux").two_samples
    fig, G = fig_grid(8.0, 1, 2, wspace=.09, width_ratios=[1.08, 1])

    def a(fig, ss):
        ax = fig.add_subplot(ss)
        for mean, info, c, lab, mk in (("cov", "all", ROLE["both"], "Model, with other fluxes", "D"), ("cov", "none", ROLE["cov"], "Model, no other flux", "o"),
                                       ("simple", "unshrunk offset", ROLE["cal"], "Mean residual of calibration samples", "^"), ("simple", "reference mean", PAL[0], "Mean rate of calibration samples", "v")):
            q = F[(F["mean"] == mean) & (F["info"] == info) & (F.flux == "mean7")].sort_values("m"); x = q.m + dict(D=-.12, o=-.04, v=.12).get(mk, .04)
            ax.vlines(x, q.lo, q.hi, color=c, lw=2.2, zorder=1); ax.plot(x, q.R2, color=c, lw=2.4, marker=mk, ms=8, mec=INK, mew=.9, label=lab, zorder=3)
        ax.axhline(0, color=MUTED, lw=1, ls="--", zorder=0); ax.set_ylim(-.38, .72); ax.set_xticks([0, 1, 2, 3, 5]); ax_style(ax, "Calibration samples of the target flux", "Mean R² over the seven fluxes", n=0); ax.set_yticks([-.2, 0, .2, .4, .6]); ax.set_xlim(-.3, 5.3)
        outside_legend(ax, above=True, pad_pt=6, ncol=1, handlelength=1.6, labelspacing=.25)

    def b(fig, ss):
        ax = fig.add_subplot(ss); y = np.arange(len(FLUXES))[::-1]
        V = [("Model, no calibration samples", [A["covariates + other fluxes", f] for f in FLUXES], ROLE["flux"], "s"), ("Mean rate of 2 calibration samples", B.loc[FLUXES].values, PAL[0], "v"), ("Model, 2 calibration samples", [A["covariates + other fluxes, 2 calibration samples", f] for f in FLUXES], ROLE["both"], "D")]
        ax.hlines(y, np.min([v[1] for v in V], 0), np.max([v[1] for v in V], 0), color=COAST, lw=2, zorder=1)
        for lab, v, c, mk in V:
            ax.scatter(v, y, s=90, marker=mk, color=c, edgecolors=INK, linewidths=.9, zorder=3, label=lab)
        ax.set_yticks(y); ax.set_yticklabels([FLUX_TEX[f] for f in FLUXES]); ax.set_xlim(1, 4.5); ax_style(ax, "Typical error of the study mean (factor)", None, n=0); ax.set_xticks([1, 2, 3, 4])
        outside_legend(ax, above=True, pad_pt=6, ncol=1, handletextpad=.1, labelspacing=.25)
    draw_panel(fig, G[0], "a", a); draw_panel(fig, G[1], "b", b); save(fig, "Fig_S07", main=True)


def s8():
    d = oof(); fig, G = fig_grid(7.3, 1, 1)

    def p(fig, ss):
        g = ss.subgridspec(3, 7, wspace=.12, hspace=.12)
        for i, (lab, _, info, m, _, _) in enumerate(INFO):
            for j, f in enumerate(FLUXES):
                ax = fig.add_subplot(g[i, j]); q = d[(d["info"] == info) & (d.m == m) & (d.flux == j)]
                if m:
                    q = q.groupby(["rep", "row"])[["y", "pred"]].mean()
                    q = q.groupby("row").mean()
                else:
                    q = q.groupby("row")[["y", "pred"]].mean()
                ax.plot([-3.3, 2.8], [-3.3, 2.8], color=INK, lw=1, ls="--", zorder=1)
                ax.scatter(q.y, q.pred, s=9, color=FLUX_COL[f], edgecolors=INK, linewidths=.25, zorder=3, rasterized=True)
                ax.set_xlim(-3.3, 2.8); ax.set_ylim(-3.3, 2.8); ax_style(ax, None, None, n=0); ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])
                ax.tick_params(labelleft=j == 0, labelbottom=i == 2)
                if i == 0:
                    txt(ax, .5, 1.02, TEX[j], transform=ax.transAxes, ha="center", va="bottom")
                if j == 0:
                    ax.set_ylabel("Predicted", fontsize=FS)
                if j == K - 1:
                    txt(ax, 1.06, .5, lab.replace("+ 2 calibration samples", "+ 2 calibration\nsamples"), transform=ax.transAxes, ha="left", va="center", rotation=270, linespacing=1.1)
                if i == 2 and j == 3:
                    ax.set_xlabel("Measured rate (log$_{10}$ mg N kg$^{-1}$ d$^{-1}$)", fontsize=FS)
    draw_panel(fig, G[0], "a", p); save(fig, "Fig_S08", letters=False, main=True)


def s9():
    from scipy.stats import norm
    d = oof(); fig, G = fig_grid(10.6, 2, 1, hspace=.10, height_ratios=[1.25, 1]); T = G[0].subgridspec(1, 2, wspace=.12); lev = np.arange(.1, 1, .1)

    def cov(q):
        z = ((q.y - q.pred).abs() / q.sd).values; return np.array([np.mean(z <= norm.ppf(.5 + l / 2)) for l in lev])

    def a(fig, ss):
        ax = fig.add_subplot(ss); ax.plot([0, 100], [0, 100], color=INK, lw=1.1, ls="--")
        for lab, _, info, m, c, mk in INFO:
            ax.plot(100 * lev, 100 * cov(d[(d["info"] == info) & (d.m == m)]), color=c, lw=2.4, marker=mk, ms=7, mec=INK, mew=.9, label=lab)
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax_style(ax, "Nominal coverage (%)", "Observed coverage (%)", n=0); ax.set_xticks(range(0, 101, 25)); ax.set_yticks(range(0, 101, 25))

    def b(fig, ss):
        ax = fig.add_subplot(ss)
        for lab, _, info, m, c, mk in INFO:
            h = np.sort(1.645 * d[(d["info"] == info) & (d.m == m)].sd.values); ax.plot(h, np.linspace(0, 1, len(h)), color=c, lw=2.8, label=lab)
        ax.axhline(.5, color=MUTED, lw=1, ls="--"); ax.set_ylim(0, 1); ax.set_xlim(.3, 1.5); ax_style(ax, "Half-width of 90% interval (log$_{10}$)", "Cumulative fraction", n=0); ax.set_xticks([.4, .8, 1.2]); ax.set_yticks([0, .25, .5, .75, 1])

    def c(fig, ss):
        ax = fig.add_subplot(ss); y = np.arange(K)[::-1]
        for lab, _, info, m, col, mk in INFO:
            q = d[(d["info"] == info) & (d.m == m)]
            v = [100 * np.mean((g.y - g.pred).abs() <= 1.645 * g.sd) for _, g in q.groupby("flux")]
            ax.scatter(v, y, s=95, color=col, marker=mk, edgecolors=INK, linewidths=.9, zorder=3)
        ax.axvline(90, color=MUTED, lw=1, ls="--"); ax.set_yticks(y); ax.set_yticklabels(TEX); ax.set_xlim(75, 100); ax_style(ax, "Coverage of 90% interval (%)", None, n=0); ax.set_xticks([75, 80, 85, 90, 95, 100])
    for ss, k, f in ((T[0], "a", a), (T[1], "b", b), (G[1], "c", c)):
        draw_panel(fig, ss, k, f)
    shared_legend(fig, fig.axes[0], ncol=3, handletextpad=.4, columnspacing=1.6); save(fig, "Fig_S09", main=True)


def s10():
    z = np.load(res("covariances.npz")); A = pd.read_csv(res("coupling_axes.csv"))
    cor = lambda S: S / np.sqrt(np.outer(np.diag(S), np.diag(S))); i = [FLUXES.index(f) for f in ORDER]; fig, G = fig_grid(7.6, 1, 2, wspace=.09, width_ratios=[1.45, 1])

    def a(fig, ss):
        ax = fig.add_subplot(ss)
        M = np.where(np.triu(np.ones((K, K)), 1) > 0, cor(z["Sb"])[np.ix_(i, i)], cor(z["Se"])[np.ix_(i, i)]); np.fill_diagonal(M, np.nan)
        im = annot_heatmap(ax, M, DIV_CMAP, -1, 1, rows=[FLUX_TEX[f] for f in ORDER], cols=[FLUX_TEX[f] for f in ORDER]); ax.set_xlabel("Below diagonal: within; above: between", fontsize=FS)
        line_colorbar(fig, ax, im, "Residual correlation", "−1", "1", y=-.245, x=.58, w=.28, h=.045)

    def b(fig, ss):
        ax = fig.add_subplot(ss); band_line(ax, A.axis, A.between, A.between_lo, A.between_hi, ROLE["between"], "Between studies", "o"); band_line(ax, A.axis, A.within, A.within_lo, A.within_hi, ROLE["within"], "Within studies", "s", "--")
        ax.set_ylim(0, .62); ax_style(ax, "Principal axis", "Share of variance", n=0); ax.set_xticks(range(1, 8)); ax.set_yticks([0, .2, .4, .6]); ax.legend(loc="upper right", fontsize=FS, borderaxespad=.1, handlelength=1.6)

    for k, f in enumerate((a, b)):
        draw_panel(fig, G[k], "ab"[k], f)
    save(fig, "Fig_S10", main=True)


def s11():
    B = pd.read_csv(res("bias.csv")); E = ["Forest", "Grassland", "Cropland"]; fig, G = fig_grid(4.4, 1, 1)

    def d(fig, ss):
        g = ss.subgridspec(1, 2, wspace=.04)
        for k, (i, t) in enumerate((("none", "Covariates only"), ("all", "Other fluxes known"))):
            ax = fig.add_subplot(g[k]); M = B[B["info"] == i].pivot(index="Ecosystem", columns="flux", values="bias").loc[E, FLUXES].values
            im = annot_heatmap(ax, M, DIV_CMAP, -.3, .3, rows=E if k == 0 else [""] * 3, cols=TEX); ax.set_title(t, fontsize=FS, color=INK, pad=6)
            if k:
                ax.tick_params(left=False); line_colorbar(fig, ax, im, "Mean held-out error (log$_{10}$)", "−0.3", "0.3", y=-.36, x=.62, w=.26, h=.10)
    draw_panel(fig, G[0], "a", d); save(fig, "Fig_S11", letters=False, main=True)


def s12():
    g0 = 100 * pd.read_csv(res("shap_groups.csv"), index_col=0); fig, G = fig_grid(7.4, 1, 1)

    def d(fig, ss):
        ax = fig.add_subplot(ss); im = annot_heatmap(ax, g0[FLUXES].T.values, SEQ_TEAL, 0, 35, "{:.0f}", rows=TEX, cols=list(g0.index))
        ax.set_xticklabels(list(g0.index), rotation=30, ha="right", rotation_mode="anchor"); line_colorbar(fig, ax, im, "Share of mean absolute SHAP value (%)", "0", "35", y=-.42, x=.74, w=.18, h=.05)
    draw_panel(fig, G[0], "a", d); save(fig, "Fig_S12", letters=False, main=True)


if __name__ == "__main__":
    for n in sys.argv[1:] or map(str, range(1, 13)):
        globals()["s" + n](); print("S" + n, flush=True)
