# -*- coding: utf-8 -*-
"""Fig. 7: the completed flux table and what completion does to pathway ratios."""
import illus as I
from figkit import *
from matplotlib.path import Path as MPath

setup()
C = pd.read_csv(res("completed_fluxes.csv")); R = pd.read_csv(res("ratios.csv")); MED = pd.read_csv(res("flux_medians.csv")).set_index(["ecosystem", "flux"])
ECO = ["Forest", "Grassland", "Cropland"]
ROWS = ["GNM", "GNR", "INH4", "INO3", "GNRa", "GNRh", "DNRA"]


def draw_a(fig, ss):
    g = ss.subgridspec(1, 3, wspace=.12)
    for k, e in enumerate(ECO):
        ax = fig.add_subplot(g[k]); d = C[C.Ecosystem == e]; n = len(d); y = np.arange(7)[::-1]; left = np.zeros(7)
        for st, c in (("measured", ROLE["measured"]), ("reported zero", ROLE["zero"]), ("completed", ROLE["completed"])):
            v = np.array([(d[f + "_status"] == st).mean() for f in ROWS])
            ax.barh(y, v, left=left, color=c, edgecolor=INK, linewidth=.9, height=.68, label=dict(completed="Filled").get(st, st.capitalize())); left += v
        ax.set_yticks(y); ax.set_yticklabels([FLUX_TEX[f] for f in ROWS] if k == 0 else [""] * 7); ax.set_xlim(0, 1); ax.set_ylim(-.55, 6.55)
        ax_style(ax, "Share of samples" if k == 1 else None, None, n=0); ax.set_xticks([0, .5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
        txt(ax, .5, 1.015, f"{e} ({n})", transform=ax.transAxes, ha="center", va="bottom")
        if k == 1:
            outside_legend(ax, above=False, pad_pt=46, ncol=3, handlelength=1.0, handletextpad=.4, columnspacing=1.2)


RAT = [("GNR:INH4", "GNR : I$_{NH4}$"), ("INO3:GNR", "I$_{NO3}$ : GNR"), ("DNRA:INO3", "DNRA : I$_{NO3}$")]


def draw_b(fig, ss):
    """One axis per ratio; three estimates for each ecosystem."""
    g = ss.subgridspec(1, 3, wspace=.12); y = np.arange(3)[::-1]
    est = (("both quantified", "Both quantified", ROLE["cov"], "o", .25), ("zeros at 0.005", "With zeros", ROLE["zero"], "s", 0), ("completed", "Completed table", ROLE["completed"], "D", -.25))
    lim = {"GNR:INH4": (.18, 8.5, (.3, 1, 3)), "INO3:GNR": (.04, 1.6, (.1, .3, 1)), "DNRA:INO3": (.04, 1.6, (.1, .3, 1))}
    for k, (r, name) in enumerate(RAT):
        ax = fig.add_subplot(g[k]); lo, hi, ticks = lim[r]
        for h, lab, c, mk, dy in est:
            q = R[(R.ratio == r) & (R.estimate == h)].set_index("ecosystem").loc[ECO]; assert q.lo.min() > lo and q.hi.max() < hi, (r, h, q.lo.min(), q.hi.max())
            ax.hlines(y + dy, q.lo, q.hi, color=INK, lw=1.3, zorder=2); ax.scatter(q.value, y + dy, s=75, marker=mk, color=c, edgecolors=INK, linewidths=.9, zorder=3, label=lab)
        for v in (.5, 1.5):
            ax.axhline(v, color=RULE, lw=1, zorder=0)
        ax.set_xscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(-.5, 2.5); ax.axvline(1, color=MUTED, lw=1, ls="--", zorder=0) if lo < 1 < hi else None
        ax_style(ax, "Ratio of gross rates" if k == 1 else None, None, n=0); ax.set_yticks(y); ax.set_yticklabels(ECO if k == 0 else [""] * 3); ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks]); ax.minorticks_off()
        txt(ax, .5, 1.015, name, transform=ax.transAxes, ha="center", va="bottom")
        if k == 1:
            outside_legend(ax, above=False, pad_pt=46, ncol=3, handletextpad=.1, columnspacing=1.2)


W0, W1 = np.log10(.03), np.log10(8.)
width = lambda v: 1.6 + 10.5 * np.clip((np.log10(v) - W0) / (W1 - W0), 0, 1)


num = lambda v: f"{v:.1f}" if v >= .995 else f"{v:.2f}"


def cycle(ax, cx, eco, d=1.58, r=.42, h=1.80):
    P = {"ON": (cx - d, 0), "NH4": (cx, 0), "NO3": (cx + d, 0)}; q = r * np.sqrt(.5)
    lab = lambda f, sep=" ": f"{FLUX_TEX[f]}{'*' if MED.loc[(eco, f)].measured + MED.loc[(eco, f)].zeros < .5 * MED.loc[(eco, f)].samples else ''}{sep}{num(MED.loc[(eco, f)].median_completed)}"
    for f, (a, b, s) in {"GNM": ("ON", "NH4", 1), "GNRa": ("NH4", "NO3", 1), "INH4": ("NH4", "ON", -1), "DNRA": ("NO3", "NH4", -1)}.items():
        x0, x1 = P[a][0], P[b][0]; k = np.sign(x1 - x0); lw = width(MED.loc[(eco, f)].median_completed)
        ax.add_patch(FancyArrowPatch((x0 + k * q, s * q), (x1 - k * q, s * q), arrowstyle="-|>", mutation_scale=9 + 1.9 * lw, lw=lw, color=FLUX_COL[f], zorder=3, connectionstyle="arc3,rad=-0.5", shrinkA=0, shrinkB=0))
        txt(ax, (x0 + x1) / 2 + {"GNM": -.10, "GNRa": .05, "INH4": .06, "DNRA": .05}[f], s * (q + .25 * abs(x1 - x0 - 2 * k * q) + .10 + lw / 114), lab(f, "\n"), ha="center", va="bottom" if s > 0 else "top", zorder=6, linespacing=1.05)
    for f, a, b, s in (("GNRh", "ON", "NO3", 1), ("INO3", "NO3", "ON", -1)):
        x0, x1 = P[a][0], P[b][0]; lw = width(MED.loc[(eco, f)].median_completed)
        ax.add_patch(FancyArrowPatch(path=MPath([(x0, s * r), (x0, s * (r + h)), (x1, s * (r + h)), (x1, s * r)], [1, 4, 4, 4]), arrowstyle="-|>", mutation_scale=9 + 1.9 * lw, lw=lw, color=FLUX_COL[f], zorder=2))
        txt(ax, cx, s * (r + .75 * h + .08 + lw / 114), lab(f), ha="center", va="bottom" if s > 0 else "top", zorder=6)
    for k, l in (("ON", "Org\nN"), ("NH4", "NH$_4^+$"), ("NO3", "NO$_3^-$")):
        ax.add_patch(Circle(P[k], r, facecolor="white", edgecolor=INK, linewidth=1.5, zorder=5)); txt(ax, *P[k], l, ha="center", va="center", zorder=6, linespacing=.95)


def draw_c(fig, ss):
    ax = fig.add_subplot(ss); step = 4.42
    for k, e in enumerate(ECO):
        cx = 2.02 + step * k; cycle(ax, cx, e); gx, gy = cx - 1.45, 2.22; txt(ax, cx + .30, 2.42, e, ha="center", va="bottom")
        if e == "Forest":
            I.tree(ax, gx - .20, gy, 1.45); I.conifer(ax, gx + .24, gy, 1.45)
        elif e == "Grassland":
            I.grass(ax, gx - .17, gy, 1.6, seed=1); I.grass(ax, gx + .20, gy, 1.4, n=5, seed=3)
        else:
            I.crop(ax, gx, gy, 1.45, n=3)
        I.ground(ax, gx - .46, gx + .46, gy)
    y = -2.92; txt(ax, 1.2, y, "Median rate (mg N kg$^{-1}$ d$^{-1}$)", va="center")
    for x, v in zip((5.35, 6.85, 8.15), (.1, 1, 5)):
        ax.plot([x, x + .62], [y, y], color=MUTED, lw=width(v), solid_capstyle="butt"); txt(ax, x + .76, y, f"{v:g}", va="center")
    txt(ax, 9.75, y, "* mostly filled", va="center")
    ax.set_xlim(0, 2 * 2.02 + 2 * step); ax.set_ylim(-3.1, 2.95); ax.set_aspect("equal"); ax.axis("off"); ax.set_gid("fixed_aspect")


if __name__ == "__main__":
    fig = publication_figure((MAIN_W, 13.3))
    G = fig.add_gridspec(3, 1, height_ratios=[3.95, 3.2, 5.3], left=0.03, right=0.992, bottom=0.02, top=0.985, hspace=0.09)
    for k, d in enumerate((draw_a, draw_b, draw_c)):
        draw_panel(fig, G[k], "abc"[k], d)
    save(fig, "Fig_07", main=True)
