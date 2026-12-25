# -*- coding: utf-8 -*-
"""Fig. 3: accuracy in new studies and withheld blocks, learning curves and three ways of dividing the data."""
from figkit import *
import json

setup()
S = pd.read_csv(res("scores.csv")); B = pd.read_csv(res("benchmark_algorithms.csv"))
K = len(FLUXES)
INFO = (("Covariates", "none", 0), ("+ other fluxes", "all", 0), ("+ 2 calibration samples", "all", 2))


def get(design, info, m, mean="cov", flux="mean7", block="all"):
    q = S[(S.design == design) & (S["info"] == info) & (S.m == m) & (S["mean"] == mean) & (S.flux == flux) & (S.block.astype(str) == str(block))]
    return q.iloc[0]


def draw_a(fig, ss):
    ax = fig.add_subplot(ss); fl = ["mean7"] + FLUXES[::-1]; y = np.r_[-.25, np.arange(1, K + 1)]
    P = B.pivot_table(index=["scheme", "model"], columns="flux", values="R2"); P["mean7"] = P[FLUXES].mean(axis=1)
    for sc, c, dy, mk in (("new study", ROLE["new"], -0.17, "o"), ("random rows", ROLE["random"], 0.17, "D")):
        q = P.loc[sc].clip(lower=-0.2)
        ax.hlines(y + dy, q[fl].quantile(.25), q[fl].max(), color=c, lw=7, zorder=1)
        ax.scatter(q[fl].median(), y + dy, s=85, marker=mk, color=c, edgecolors=INK, linewidths=0.9, zorder=3, label="New studies" if sc[0] == "n" else "Random samples")
    ax.axhline(.38, color=RULE, lw=1, zorder=0)
    ax.set_yticks(y); ax.set_yticklabels([FLUX_TEX.get(f, "Mean") for f in fl]); ax.set_xlim(-0.15, 0.75); ax.set_ylim(-0.85, K + 0.6); ax.axvline(0, color=MUTED, lw=1, ls="--", zorder=0)
    ax_style(ax, "R² of 21 algorithms", None, n=0); ax.set_xticks([0, .2, .4, .6])
    outside_legend(ax, above=True, pad_pt=6, ncol=1, handletextpad=0.2, labelspacing=0.25)


BLOCKS = [("Random samples", "random", "all"), ("New studies", "main", "all"), ("Withheld regions", "region", "pooled"), ("Withheld ecosystems", "ecosystem", "pooled"),
          ("After 2015", "time", "2015"), ("After 2018", "time", "2018")]


def draw_b(fig, ss):
    ax = fig.add_subplot(ss); n = len(BLOCKS); y = np.arange(n)[::-1]
    for yy, (lab, d, b) in zip(y, BLOCKS):
        for (i, m), c, mk, dy, xx in zip((("none", 0), ("all", 0), ("all", 2)), (ROLE["cov"], ROLE["flux"], ROLE["both"]), "osD", (.25, 0, -.25), (.91, 1.12, 1.33)):
            q = get(d, i, m, block=b)
            ax.hlines(yy + dy, max(q.lo, -.12), q.hi, color=c, lw=3.2, zorder=1); ax.scatter(q.R2, yy + dy, s=80, color=c, marker=mk, edgecolors=INK, linewidths=.9, zorder=3)
            txt(ax, xx, yy, cell_text(q.R2), ha="center", va="center")
    for h in (n - 1.5, n - 4.5):
        ax.axhline(h, color=RULE, lw=1, zorder=0)
    ax.set_yticks(y); ax.set_yticklabels([b[0] for b in BLOCKS]); ax.set_ylim(-.55, n - .45); ax.set_xlim(-.13, 1.42)
    ax.axvline(0, color=MUTED, lw=1, ls="--", zorder=0)
    ax_style(ax, "Mean R² of seven fluxes", None, n=0); ax.set_xticks([0, .2, .4, .6]); trim_xaxis(ax, .74); ax.xaxis.label.set_x(.29)
    h = [Line2D([], [], ls="none", marker=m, ms=9, mfc=c, mec=INK, mew=.9, label=l) for m, c, l in (("o", ROLE["cov"], "Covariates"), ("s", ROLE["flux"], "+ other fluxes"), ("D", ROLE["both"], "+ 2 calibration samples"))]
    outside_legend(ax, above=True, pad_pt=6, ncol=2, handles=h, handletextpad=0.1, columnspacing=0.9, labelspacing=0.25)


def draw_c(fig, ss):
    """Learning curves: the same new studies predicted from 25% to 100% of the training studies."""
    g = ss.subgridspec(1, 3, wspace=.07); x = list(json.load(open(res("curve_sizes.json"))).values()); hs = None
    for k, (lab, info, m) in enumerate(INFO):
        ax = fig.add_subplot(g[k])
        for f in FLUXES + ["mean7"]:
            q = [get(d, info, m, flux=f, block=b).R2 for d, b in (("curve", "25"), ("curve", "50"), ("curve", "75"), ("main", "all"))]
            kw = dict(color=INK, lw=2.6, ls="--", marker="D", mfc="white", mew=1.2, zorder=5) if f == "mean7" else dict(color=FLUX_COL[f], lw=2.2, marker="o", mew=.9)
            ax.plot(x, np.clip(q, -.6, None), ms=7, mec=INK, label=FLUX_TEX.get(f, "Mean"), **kw)
        ax.axhline(0, color=MUTED, lw=1, ls="--", zorder=0); ax.set_ylim(-.65, .95); ax_style(ax, "Training studies" if k == 1 else None, "R² in new studies" if k == 0 else None, n=0)
        ax.set_xticks(x); ax.set_xticklabels([f"{v:.0f}" for v in x]); ax.set_yticks([-.5, 0, .5]); ax.tick_params(labelleft=k == 0); txt(ax, .5, 1.01, lab, transform=ax.transAxes, ha="center", va="bottom")
        if k == 1:
            outside_legend(ax, above=False, pad_pt=46, ncol=8, handletextpad=.3, handlelength=1.2, columnspacing=.9)


SPLITS = (("random", ROLE["random"], "D", "Random samples"), ("study", PAL[3], "s", "Studies held out"), ("main", ROLE["new"], "o", "Studies and shared sites held out"))


def draw_d(fig, ss):
    g = ss.subgridspec(1, 3, wspace=.07); fl = ["mean7"] + FLUXES[::-1]; y = np.arange(8)
    for k, (lab, info, m) in enumerate(INFO):
        ax = fig.add_subplot(g[k]); V = [[get(d, info, m, flux=f).R2 for f in fl] for d, *_ in SPLITS]
        ax.hlines(y, np.min(V, 0), np.max(V, 0), color=COAST, lw=2, zorder=1)
        for v, (_, c, mk, l) in zip(V, SPLITS):
            ax.scatter(v, y, s=75, color=c, marker=mk, edgecolors=INK, linewidths=.9, zorder=3, label=l)
        ax.set_yticks(y); ax.set_yticklabels([FLUX_TEX.get(f, "Mean") for f in fl] if k == 0 else [""] * 8); ax.set_xlim(-.05, 1); ax.set_ylim(-.6, 7.6); ax.axhline(.5, color=RULE, lw=1)
        ax_style(ax, "R²" if k == 1 else None, None, n=0); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["0", "", "0.5", "", "1"]); txt(ax, .5, 1.01, lab, transform=ax.transAxes, ha="center", va="bottom")
        if k == 1:
            outside_legend(ax, above=False, pad_pt=46, ncol=3, handletextpad=.1, columnspacing=1)


if __name__ == "__main__":
    fig = publication_figure((MAIN_W, 13.0))
    G = fig.add_gridspec(3, 1, height_ratios=[4.6, 3.7, 4.1], left=0.03, right=0.992, bottom=0.02, top=0.985, hspace=0.09)
    g = G[0].subgridspec(1, 2, width_ratios=[1, 1.95], wspace=0.09)
    draw_panel(fig, g[0], "a", draw_a); draw_panel(fig, g[1], "b", draw_b); draw_panel(fig, G[1], "c", draw_c); draw_panel(fig, G[2], "d", draw_d)
    save(fig, "Fig_03", main=True)
