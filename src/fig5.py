# -*- coding: utf-8 -*-
"""Fig. 5: which measurements are worth making in a new study."""
from figkit import *

setup()
S = pd.read_csv(res("scores.csv")); S = S[(S.design == "main") & (S["mean"] == "cov")]
INF = pd.read_csv(res("information.csv"))
CAMP = [("none", "Covariates\nonly"), ("GNM", "GNM"), ("GNM+GNR", "GNM +\nGNR"), ("pool dilution", "Pool\ndilution"), ("all", "All\nothers")]
COLS = FLUXES + ["mean7"]


def draw_a(fig, ss):
    """Rows: predicted flux; columns: measured fluxes."""
    g = ss.subgridspec(1, 2, wspace=.04)
    for k, m in enumerate((0, 2)):
        ax = fig.add_subplot(g[k])
        q = S[S.m == m].pivot_table(index="info", columns="flux", values="R2").loc[[c for c, _ in CAMP], COLS].values.T; assert .1 <= q.min() and q.max() <= .9
        im = annot_heatmap(ax, q, SEQ_TEAL, 0.1, 0.9, rows=[FLUX_TEX.get(f, "Mean") for f in COLS] if k == 0 else [""] * 8, cols=[l for _, l in CAMP])
        ax.axhline(6.5, color="white", lw=5); ax.set_title(f"{'No' if m == 0 else 'Two'} calibration samples", fontsize=FS, color=INK, pad=6)
        if k:
            ax.tick_params(left=False)
        else:
            ax.set_ylabel("Predicted flux", fontsize=FS)
    line_colorbar(fig, ax, im, "R² in new studies", "0.1", "0.9", y=-.265, x=.70, w=.20, h=.045)


def draw_b(fig, ss):
    ax = fig.add_subplot(ss); src = FLUXES + ["GNM+GNR", "all"]
    M = 100 * INF[INF.m == 0].pivot(index="target", columns="measured", values="removed").loc[FLUXES, src].values; assert np.nanmax(M) <= 80
    im = annot_heatmap(ax, M, SEQ_TEAL, 0, 80, fmt="{:.0f}", rows=[FLUX_TEX[f] for f in FLUXES], cols=[FLUX_TEX.get(f, dict(all="All\nothers").get(f, "GNM +\nGNR")) for f in src])
    ax.axvline(6.5, color="white", lw=5); ax.set_ylabel("Predicted flux", fontsize=FS); ax.set_xlabel("Measured in all samples", fontsize=FS, ha="left", x=0, labelpad=-2)
    line_colorbar(fig, ax, im, "Residual variance removed (%)", "0", "80", y=-.275, x=.84, w=.11, h=.045)


PAIRS = [("INH4", "GNM"), ("GNRa", "GNR"), ("GNM", "INH4"), ("GNR", "GNM"), ("INO3", "GNR"), ("DNRA", "INO3")]
RULES = [("covariates", "Covariates", ROLE["cov"], "o"), ("ratio", "Constant ratio", ROLE["cal"], "^"), ("regression", "Regression", PAL[4], "v"), ("model_all_fluxes", "Coupling model, all other fluxes", ROLE["flux"], "s")]


def draw_c(fig, ss):
    """One measured flux used through a constant ratio or a regression, against the coupling model."""
    ax = fig.add_subplot(ss); Q = pd.read_csv(res("simple_rules.csv")).set_index(["target", "measured", "estimate"]); n = len(PAIRS); low = 1
    for i, (t, m) in enumerate(PAIRS):
        for k, (e, lab, c, mk) in enumerate(RULES):
            q = Q.loc[(t, m, e)]; x = i + (k - 1.5) * .19; low = min(low, q.lo)
            ax.vlines(x, q.lo, q.hi, color=c, lw=2.6, zorder=1); ax.scatter(x, q.R2, s=75, marker=mk, color=c, edgecolors=INK, linewidths=.9, zorder=3, label=lab if i == 0 else None)
        if i:
            ax.axvline(i - .5, color=RULE, lw=1, zorder=0)
    ax.axhline(0, color=MUTED, lw=1, ls="--", zorder=0); ax.set_xlim(-.5, n - .5); ax.set_ylim(-.65, .95); assert low > -.65
    ax_style(ax, None, "R² in new studies", n=0); ax.set_xticks(range(n)); ax.set_xticklabels([f"{FLUX_TEX[t]} from {FLUX_TEX[m]}" for t, m in PAIRS]); ax.set_yticks([-.5, 0, .5]); outside_legend(ax, above=True, pad_pt=6, ncol=4, handletextpad=.1, columnspacing=1.0)


if __name__ == "__main__":
    fig = publication_figure((MAIN_W, 13.0))
    G = fig.add_gridspec(3, 1, height_ratios=[4.5, 4.2, 3.6], left=0.03, right=0.992, bottom=0.02, top=0.985, hspace=0.09)
    for k, d in enumerate((draw_a, draw_b, draw_c)):
        draw_panel(fig, G[k], "abc"[k], d)
    save(fig, "Fig_05", main=True)
