# -*- coding: utf-8 -*-
"""Fig. 5: which measurements are worth making in a new study."""
from figkit import *

setup()
S = pd.read_csv(res("scores.csv")); S = S[(S.design == "main") & (S["mean"] == "cov")]
F = pd.read_csv(res("scores_fixed_studies.csv")); INF = pd.read_csv(res("information.csv"))
CAMP = [("none", "Covariates only"), ("GNM", "GNM"), ("GNM+GNR", "GNM + GNR"), ("pool dilution", "Pool dilution\n(4 fluxes)"), ("all", "All other fluxes")]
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


def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    for mean, info, c, lab, mk in (("cov", "all", ROLE["both"], "Model, with other fluxes", "D"), ("cov", "none", ROLE["cal"], "Model, no other flux", "s"),
                                   ("simple", "unshrunk offset", PAL[4], "Mean offset of the calibration samples", "^"), ("simple", "reference mean", PAL[0], "Mean rate of the calibration samples", "v")):
        q = F[(F["mean"] == mean) & (F["info"] == info) & (F.flux == "mean7")].sort_values("m")
        x = q.m + dict(D=-.12, s=-.04, v=.12).get(mk, .04)
        ax.vlines(x, q.lo, q.hi, color=c, lw=2.2, zorder=1); ax.plot(x, q.R2, color=c, lw=2.6, marker=mk, ms=8.5, mec=INK, mew=.9, label=lab, zorder=3)
    ax.axhline(0, color=MUTED, lw=1, ls="--", zorder=0); ax.set_ylim(-.62, .8); ax.set_xticks([0, 1, 2, 3, 5])
    ax_style(ax, "Calibration samples of the target flux", "Mean R² over the seven fluxes", n=0); ax.set_yticks([-.2, 0, .2, .4, .6, .8]); ax.set_xlim(-.3, 5.3)
    ax.legend(loc="lower right", fontsize=FS, handlelength=1.7, labelspacing=.3, borderaxespad=.1)


if __name__ == "__main__":
    fig = publication_figure((16.8, 11.6))
    G = fig.add_gridspec(2, 1, height_ratios=[4.6, 5.6], left=0.045, right=0.985, bottom=0.03, top=0.985, hspace=0.10)
    g = G[1].subgridspec(1, 2, width_ratios=[1.05, 1], wspace=0.16)
    draw_panel(fig, G[0], "a", draw_a); draw_panel(fig, g[0], "b", draw_b); draw_panel(fig, g[1], "c", draw_c)
    save(fig, "Fig_05")
