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
    g = ss.subgridspec(1, 8, wspace=0.10)
    for k, f in enumerate(["mean7"] + FLUXES):
        ax = fig.add_subplot(g[k])
        for mean, info, c, lab, mk, ls in CURVES:
            q = curve(mean, info, f)
            if k == 0:
                ax.fill_between(range(4), q.lo, q.hi, color=c, alpha=.28, lw=0)
            ax.plot(range(4), q.R2, color=c, lw=2.4, ls=ls, marker=mk, ms=7, mec=INK, mew=.9, label=lab)
        ax.axhline(0, color=MUTED, lw=1, ls="--", zorder=0)
        ax_style(ax, None, "R² in new studies" if k == 0 else None, n=0); ax.set_xticks(range(4)); ax.set_xticklabels(M); ax.set_ylim(-0.15, 0.95); ax.set_yticks([0, .2, .4, .6, .8]); ax.set_xlim(-.35, 3.35)
        if k:
            ax.tick_params(labelleft=False)
        txt(ax, .5, 1.0, "Mean of seven" if k == 0 else FLUX_TEX[f], transform=ax.transAxes, ha="center", va="bottom")
        if k == 4:
            ax.set_xlabel("Calibration samples of the target flux", fontsize=FS, labelpad=6, x=0.0)
        if k == 0:
            hs, ls_ = ax.get_legend_handles_labels()
    fig._leg = (hs, ls_)
    ax0 = fig.axes[-8]
    ax0.legend(hs, ls_, loc="lower left", bbox_to_anchor=(0.6, 1.10), ncol=4, fontsize=FS, handlelength=1.8, columnspacing=1.6, borderaxespad=0)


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
        ax.set_xlim(-.06, 1); ax.set_ylim(-.6, 7.6); ax_style(ax, "R²", None, n=0); ax.set_xticks([0, .2, .4, .6, .8]); txt(ax, .5, 1.0, ttl, transform=ax.transAxes, ha="center", va="bottom")
        if k:
            ax.tick_params(labelleft=False)
        else:
            hs, l = ax.get_legend_handles_labels()
    whole = fig.add_subplot(g[:]); whole.axis("off")                  # carries the legend of both halves
    outside_legend(whole, above=True, pad_pt=26, ncol=2, handles=hs, labels=l, handletextpad=.1, columnspacing=1.0, labelspacing=.35)


def draw_d(fig, ss):
    ax = fig.add_subplot(ss); y = dots(ax, FLUXES, lambda q: 10 ** q.RMSE)
    for st, xx in zip(STATES, (7.6, 8.7, 9.8)):
        for yy, cv in zip(y, state(st).cover90.loc[FLUXES]):
            txt(ax, xx, yy, f"{100 * cv:.0f}", ha="center", va="center")
        ax.scatter(xx, len(y) - .25, s=90, marker=st[5], color=st[4], edgecolors=INK, linewidths=.9, zorder=3, clip_on=False)
    ax.set_xlim(1, 10.6); ax.set_ylim(-.6, len(y) + .25)
    ax_style(ax, "Typical error (factor)", None, n=0); ax.set_xticks([1, 2, 3, 4, 5, 6]); trim_xaxis(ax, 6.6); ax.xaxis.label.set_x(.3)
    txt(ax, 8.7, len(y) + .15, "90% interval,\ncoverage (%)", ha="center", va="bottom", linespacing=1.1)


if __name__ == "__main__":
    fig = publication_figure((16.8, 11.0))
    G = fig.add_gridspec(2, 1, height_ratios=[4.7, 5.5], left=0.045, right=0.985, bottom=0.03, top=0.985, hspace=0.12)
    g = G[1].subgridspec(1, 3, width_ratios=[1.0, 1.6, 1.25], wspace=0.18)
    draw_panel(fig, G[0], "a", draw_a)
    for k, (l, d) in enumerate((("b", draw_b), ("c", draw_c), ("d", draw_d))):
        draw_panel(fig, g[k], l, d)
    save(fig, "Fig_04")
