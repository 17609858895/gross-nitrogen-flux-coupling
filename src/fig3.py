# -*- coding: utf-8 -*-
"""Fig. 3: prediction from environmental covariates in new studies and in withheld blocks."""
from figkit import *

setup()
S = pd.read_csv(res("scores.csv")); B = pd.read_csv(res("benchmark_algorithms.csv"))
K = len(FLUXES)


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
    ax.set_yticks(y); ax.set_yticklabels([FLUX_TEX.get(f, "Mean") for f in fl]); ax.set_xlim(-0.1, 0.75); ax.set_ylim(-0.85, K + 0.6); ax.axvline(0, color=MUTED, lw=1, ls="--", zorder=0)
    ax_style(ax, "R² of 21 algorithms, covariates", None, n=0); ax.set_xticks([0, .2, .4, .6])
    outside_legend(ax, above=True, pad_pt=6, ncol=1, handletextpad=0.2, labelspacing=0.25)


BLOCKS = [("Random samples", "random", "all"), ("New studies", "main", "all"), ("Withheld regions", "region", "pooled"), ("Withheld ecosystems", "ecosystem", "pooled"),
          ("After 2015", "time", "2015"), ("After 2018", "time", "2018")]


def draw_b(fig, ss):
    ax = fig.add_subplot(ss); n = len(BLOCKS); y = np.arange(n)[::-1]
    for yy, (lab, d, b) in zip(y, BLOCKS):
        for (i, m), c, mk, dy, xx in zip((("none", 0), ("all", 0), ("all", 2)), (ROLE["cov"], ROLE["flux"], ROLE["both"]), "osD", (.25, 0, -.25), (.92, 1.12, 1.32)):
            q = get(d, i, m, block=b)
            ax.hlines(yy + dy, max(q.lo, -.12), q.hi, color=c, lw=3.2, zorder=1); ax.scatter(q.R2, yy + dy, s=80, color=c, marker=mk, edgecolors=INK, linewidths=.9, zorder=3)
            txt(ax, xx, yy, cell_text(q.R2), ha="center", va="center")
    for h in (n - 1.5, n - 4.5):
        ax.axhline(h, color=RULE, lw=1, zorder=0)
    ax.set_yticks(y); ax.set_yticklabels([b[0] for b in BLOCKS]); ax.set_ylim(-.55, n - .45); ax.set_xlim(-.13, 1.42)
    ax.axvline(0, color=MUTED, lw=1, ls="--", zorder=0)
    ax_style(ax, "Mean R² over the seven fluxes", None, n=0); ax.set_xticks([0, .2, .4, .6]); trim_xaxis(ax, .74); ax.xaxis.label.set_x(.30)
    h = [Line2D([], [], ls="none", marker=m, ms=9, mfc=c, mec=INK, mew=.9, label=l) for m, c, l in (("o", ROLE["cov"], "Covariates"), ("s", ROLE["flux"], "+ other fluxes"), ("D", ROLE["both"], "+ 2 calibration samples"))]
    outside_legend(ax, above=True, pad_pt=6, ncol=2, handles=h, handletextpad=0.1, columnspacing=0.9, labelspacing=0.25)


if __name__ == "__main__":
    fig = publication_figure((14.6, 6.4))
    G = fig.add_gridspec(1, 2, width_ratios=[1, 1.65], left=0.045, right=0.985, bottom=0.03, top=0.96, wspace=0.18)
    for k, (l, d) in enumerate((("a", draw_a), ("b", draw_b))):
        draw_panel(fig, G[k], l, d)
    save(fig, "Fig_03")
