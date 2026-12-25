# -*- coding: utf-8 -*-
"""Fig. 4: what other fluxes and calibration samples add, with and without covariates."""
from figkit import *

setup()
S = pd.read_csv(res("scores.csv")); S = S[S.design == "main"]
A = pd.read_csv(res("attribution.csv"))
M = [0, 1, 2, 3]
CURVES = (("cov", "all", ROLE["both"], "Covariates + other fluxes", "D", "-"), ("grand", "all", ROLE["flux"], "Other fluxes only", "s", "-"),
          ("cov", "none", ROLE["cov"], "Covariates only", "o", "-"), ("grand", "none", ROLE["bare"], "One mean per flux", "^", "--"))


def curve(mean, info, flux, col="R2"):
    return S[(S["mean"] == mean) & (S["info"] == info) & (S.flux == flux)].set_index("m").loc[M]


def draw_a(fig, ss):
    g = ss.subgridspec(2, 4, wspace=0.07, hspace=0.20)
    for k, f in enumerate(["mean7"] + FLUXES):
        ax = fig.add_subplot(g[k // 4, k % 4])
        for mean, info, c, lab, mk, ls in CURVES:
            q = curve(mean, info, f)
            if k == 0:
                ax.fill_between(range(4), q.lo, q.hi, color=c, alpha=.28, lw=0)
            ax.plot(range(4), q.R2, color=c, lw=2.2, ls=ls, marker=mk, ms=7, mec=INK, mew=.9, label=lab)
        ax.axhline(0, color=MUTED, lw=1, ls="--", zorder=0)
        ax_style(ax, None, "R² in new studies" if k % 4 == 0 else None, n=0); ax.set_xticks(range(4)); ax.set_xticklabels(M); ax.set_ylim(-0.15, 0.95); ax.set_yticks([0, .4, .8]); ax.set_xlim(-.35, 3.35)
        ax.tick_params(labelleft=k % 4 == 0, labelbottom=k > 3); txt(ax, .5, 1.0, "Mean of seven" if k == 0 else FLUX_TEX[f], transform=ax.transAxes, ha="center", va="bottom")
        if k == 0:
            ax.legend(loc="lower left", bbox_to_anchor=(-.2, 1.16), ncol=4, fontsize=FS, handlelength=1.6, handletextpad=.4, columnspacing=1.0, borderaxespad=0)
        if k == 5:
            ax.set_xlabel("Calibration samples of the target flux", fontsize=FS, labelpad=4, x=1.035)


def draw_b(fig, ss):
    ax = fig.add_subplot(ss); d = A[(A.m == 2) & (A.flux == "mean7")].set_index("source").loc[["covariates", "other fluxes", "calibration samples"][::-1]]
    y = np.arange(3); c = [ROLE["cal"], ROLE["flux"], ROLE["cov"]]
    ax.barh(y, d.mean_gain, color=c, edgecolor=INK, linewidth=.9, height=.5, zorder=2)
    ax.hlines(y, d.smallest, d.largest, color=INK, lw=1.8, zorder=3)
    for yy, (_, r) in zip(y, d.iterrows()):
        for x, mk in ((r["first"], "o"), (r["last"], "s")):
            ax.scatter(x, yy, s=62, marker=mk, color="white", edgecolors=INK, linewidths=1.2, zorder=4)
        txt(ax, .53, yy, f"{r.mean_gain:.2f}", va="center", ha="center")
    txt(ax, .53, 2.42, "mean", ha="center", va="bottom")
    ax.set_yticks(y); ax.set_yticklabels(["2 calibration\nsamples", "Other\nfluxes", "Covariates"]); ax.set_xlim(0, 0.60); ax.set_ylim(-.6, 2.8)
    ax_style(ax, "Gain in mean R²", None, n=0); ax.set_xticks([0, .2, .4]); trim_xaxis(ax, .41); ax.xaxis.label.set_x(.38)
    h = [Line2D([], [], ls="none", marker=m, ms=8, mfc="white", mec=INK, label=l) for m, l in (("o", "added first"), ("s", "added last"))]
    outside_legend(ax, above=True, pad_pt=6, ncol=1, handles=h, handletextpad=0.1, labelspacing=.35)


STATES = [("Covariates", "cov", "none", 0, ROLE["cov"], "o"), ("+ other fluxes", "cov", "all", 0, ROLE["flux"], "s"),
          ("+ 2 calibration samples", "cov", "all", 2, ROLE["both"], "D")]


def state(st):
    return S[(S["mean"] == st[1]) & (S["info"] == st[2]) & (S.m == st[3])].set_index("flux")


def dots(ax, cols, get):
    """One row per flux, one symbol per state, joined by a line."""
    y = np.arange(len(cols))[::-1]; V = np.array([get(state(st)).loc[cols].values for st in STATES])
    ax.hlines(y, V.min(0), V.max(0), color=COAST, lw=2, zorder=1)
    for st, v in zip(STATES, V):
        ax.scatter(v, y, s=90, marker=st[5], color=st[4], edgecolors=INK, linewidths=.9, zorder=3, label=st[0])
    ax.set_yticks(y); ax.set_yticklabels([FLUX_TEX.get(f, "Mean") for f in cols]); return y


def draw_c(fig, ss):
    g = ss.subgridspec(1, 2, wspace=.08); cols = FLUXES + ["mean7"]
    for k, (col, ttl) in enumerate((("R2_within", "Samples of a study"), ("R2_study", "Study means"))):
        ax = fig.add_subplot(g[k]); dots(ax, cols, lambda q: q[col]); ax.axhline(.5, color=RULE, lw=1, zorder=0); ax.axvline(0, color=MUTED, lw=1, ls="--", zorder=0)
        ax.set_xlim(-.06, 1); ax.set_ylim(-.6, 7.6); ax_style(ax, "R² in new studies" if k == 0 else None, None, n=0); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["0", "", "0.5", "", "1"]); txt(ax, .5, 1.0, ttl, transform=ax.transAxes, ha="center", va="bottom")
        if k:
            ax.tick_params(labelleft=False)
        else:
            ax.xaxis.label.set_x(1.04); hs, l = ax.get_legend_handles_labels()
    whole = fig.add_subplot(g[:]); whole.axis("off")                  # carries the legend of both halves
    outside_legend(whole, above=True, pad_pt=24, ncol=2, handles=hs, labels=l, handletextpad=.1, columnspacing=1.0, labelspacing=.25)


def draw_d(fig, ss):
    """Typical error (left) and share of rates inside the 90% interval (right)."""
    g = ss.subgridspec(1, 2, width_ratios=[1.45, 1], wspace=.06); ax = fig.add_subplot(g[0]); dots(ax, FLUXES, lambda q: 10 ** q.RMSE)
    ax.set_xlim(1, 6.6); ax.set_ylim(-.5, 6.5); ax_style(ax, "Typical error (factor)", None, n=0); ax.set_xticks(range(1, 7)); h, l = ax.get_legend_handles_labels()
    b = fig.add_subplot(g[1]); C = np.array([100 * state(st).cover90.loc[FLUXES].values for st in STATES]).T; assert C.min() > 70
    annot_heatmap(b, C, SEQ_TEAL, 70, 100, fmt="{:.0f}", rows=[""] * 7, cols=[""] * 3); b.tick_params(length=0); b.set_xlabel("Coverage of the 90% interval (%)", fontsize=FS, labelpad=21)
    for k, st in enumerate(STATES):
        b.scatter(k, 6.95, s=90, marker=st[5], color=st[4], edgecolors=INK, linewidths=.9, clip_on=False, zorder=5)
    b.set_ylim(6.5, -.5)


if __name__ == "__main__":
    fig = publication_figure((MAIN_W, 13.7))
    G = fig.add_gridspec(3, 1, height_ratios=[5.4, 4.3, 2.9], left=0.03, right=0.992, bottom=0.02, top=0.985, hspace=0.09)
    g = G[1].subgridspec(1, 2, width_ratios=[1.0, 1.75], wspace=0.10)
    draw_panel(fig, G[0], "a", draw_a); draw_panel(fig, g[0], "b", draw_b); draw_panel(fig, g[1], "c", draw_c); draw_panel(fig, G[2], "d", draw_d)
    save(fig, "Fig_04", main=True)
