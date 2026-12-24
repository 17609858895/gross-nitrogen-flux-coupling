# -*- coding: utf-8 -*-
"""Fig. 5: which measurements are worth making in a new study."""
from figkit import *

setup()
S = pd.read_csv(res("scores.csv")); S = S[(S.design == "main") & (S["mean"] == "cov")]
INF = pd.read_csv(res("information.csv"))
CAMP = [("none", "Covariates only"), ("GNM", "GNM"), ("GNM+GNR", "GNM + GNR"), ("pool dilution", "Pool dilution\n(4 fluxes)"), ("all", "All others\nmeasured")]
COLS = FLUXES + ["mean7"]


def draw_a(fig, ss):
    g = ss.subgridspec(2, 2, height_ratios=[1, .06], hspace=.42, wspace=.05); im = None
    for k, m in enumerate((0, 2)):
        ax = fig.add_subplot(g[0, k])
        q = S[S.m == m].pivot_table(index="info", columns="flux", values="R2").loc[[c for c, _ in CAMP], COLS].values
        im = annot_heatmap(ax, q, SEQ_TEAL, 0.1, 0.9, rows=[l for _, l in CAMP] if k == 0 else [""] * 5, cols=[FLUX_TEX.get(f, "Mean") for f in COLS])
        ax.axvline(6.5, color="white", lw=5); ax.set_title(f"{'No' if m == 0 else 'Two'} calibration samples", fontsize=FS, color=INK, pad=6)
        if k:
            ax.tick_params(left=False)
    hcolorbar(fig, fig.add_subplot(g[1, :]), im, "R² in new studies", [.1, .3, .5, .7, .9])


def draw_b(fig, ss):
    g = ss.subgridspec(2, 1, height_ratios=[1, .06], hspace=.62); ax = fig.add_subplot(g[0])
    rows = FLUXES + ["GNM+GNR", "all"]
    M = 100 * INF[INF.m == 0].pivot(index="measured", columns="target", values="removed").loc[rows, FLUXES].values
    im = annot_heatmap(ax, M, SEQ_TEAL, 0, 80, fmt="{:.0f}", rows=[FLUX_TEX.get(f, dict(all="All other fluxes").get(f, "GNM + GNR")) for f in rows], cols=[FLUX_TEX[f] for f in FLUXES])
    ax.axhline(6.5, color="white", lw=5); ax.set_xlabel("Predicted flux", fontsize=FS); ax.set_ylabel("Measured in all samples", fontsize=FS)
    hcolorbar(fig, fig.add_subplot(g[1]), im, "Residual variance removed (%)", [0, 20, 40, 60, 80])


PAIRS = [("INH4", "GNM"), ("GNRa", "GNR"), ("GNM", "INH4"), ("GNR", "GNM"), ("INO3", "GNR"), ("DNRA", "INO3")]
RULES = [("covariates", "Covariates", ROLE["cov"], "o"), ("ratio", "Constant ratio", ROLE["cal"], "^"), ("regression", "Regression", PAL[4], "v"), ("model_all_fluxes", "Coupling model, all other fluxes", ROLE["flux"], "s")]


def draw_c(fig, ss):
    """One measured flux used through a constant ratio or a regression, against the coupling model."""
    ax = fig.add_subplot(ss); Q = pd.read_csv(res("simple_rules.csv")).set_index(["target", "measured", "estimate"]); n = len(PAIRS)
    for i, (t, m) in enumerate(PAIRS):
        for k, (e, lab, c, mk) in enumerate(RULES):
            q = Q.loc[(t, m, e)]; y = n - 1 - i + (1.5 - k) * .19
            ax.hlines(y, max(q.lo, -.4), min(q.hi, .95), color=c, lw=2.6, zorder=1); ax.scatter(q.R2, y, s=75, marker=mk, color=c, edgecolors=INK, linewidths=.9, zorder=3, label=lab if i == 0 else None)
        if i:
            ax.axhline(n - i - .5, color=RULE, lw=1, zorder=0)
    ax.axvline(0, color=MUTED, lw=1, ls="--", zorder=0); ax.set_yticks(range(n)[::-1]); ax.set_yticklabels([f"{FLUX_TEX[t]} from {FLUX_TEX[m]}" for t, m in PAIRS]); ax.set_ylim(-.55, n - .45); ax.set_xlim(-.4, .95)
    ax_style(ax, "R² in new studies", None, n=0); ax.set_xticks([-.4, -.2, 0, .2, .4, .6, .8]); outside_legend(ax, above=True, pad_pt=6, ncol=2, handletextpad=.1, columnspacing=1.0, labelspacing=.3)


if __name__ == "__main__":
    fig = publication_figure((16.8, 11.6))
    G = fig.add_gridspec(2, 1, height_ratios=[4.6, 5.6], left=0.045, right=0.985, bottom=0.03, top=0.985, hspace=0.10)
    g = G[1].subgridspec(1, 2, width_ratios=[1.05, 1], wspace=0.16)
    draw_panel(fig, G[0], "a", draw_a); draw_panel(fig, g[0], "b", draw_b); draw_panel(fig, g[1], "c", draw_c)
    save(fig, "Fig_05")
