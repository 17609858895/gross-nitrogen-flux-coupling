# -*- coding: utf-8 -*-
"""Fig. 6: how the residual rates vary together within and between studies."""
from figkit import *

setup(); plt.rcParams["mathtext.fontset"] = "custom"      # dashes in pair names from the same typeface
E = pd.read_csv(res("coupling_pairs.csv")); SUB = pd.read_csv(res("coupling_cross.csv"))
POS, NEG = PAL[0], PAL[1]
RING = ["GNR", "GNRa", "DNRA", "INO3", "INH4", "GNM", "GNRh"]
NODE = {f: (2.05 * np.sin(2 * np.pi * k / 7), 2 * np.cos(2 * np.pi * k / 7)) for k, f in enumerate(RING)}
SHIFT = {("GNR", "DNRA"): .62, ("GNM", "GNRa"): .42, ("GNR", "INO3"): .56}       # label positions along the lines


def short(v):
    s = f"{0.0 if abs(v) < .005 else v:.2f}"
    return s.replace("0.", ".", 1).replace("-", "−")


def network(ax, col, label_min):
    ax.set_xlim(-2.4, 2.4); ax.set_ylim(-2.35, 2.5); ax.axis("off")
    for _, e in E.sort_values(col).iterrows():
        v, sig = e[col], e[col + "_lo"] > 0 or e[col + "_hi"] < 0
        (x0, y0), (x1, y1) = NODE[e.a], NODE[e.b]
        if not sig:
            continue
        ax.plot([x0, x1], [y0, y1], color=POS if v > 0 else NEG, lw=1 + 11 * abs(v), alpha=.25 + .75 * min(1, abs(v) / .6), solid_capstyle="round", zorder=2 + abs(v))
        if abs(v) >= label_min:
            t = SHIFT.get((e.a, e.b), .5)
            ax.text(x0 + t * (x1 - x0), y0 + t * (y1 - y0), short(v), ha="center", va="center", fontsize=FS, color=INK, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=.92))
    for f, (x, y) in NODE.items():
        ax.scatter([x], [y], s=1600, color=FLUX_COL[f], edgecolors=INK, linewidths=1.2, zorder=7); ax.text(x, y, FLUX_TEX[f], ha="center", va="center", fontsize=FS, color=INK, zorder=8)


def draw_a(fig, ss):
    ax = fig.add_subplot(ss); network(ax, "within", .25); txt(ax, .5, 1.0, "Within studies", transform=ax.transAxes, ha="center", va="bottom")


def draw_b(fig, ss):
    ax = fig.add_subplot(ss); network(ax, "between", .45); txt(ax, .5, 1.0, "Between studies", transform=ax.transAxes, ha="center", va="bottom")


def draw_c(fig, ss):
    ax = fig.add_subplot(ss); sig = ((E.diff_lo > 0) | (E.diff_hi < 0)).values
    ax.plot([-1, 1], [-1, 1], color=INK, lw=1.1, ls="--", zorder=1); ax.axhline(0, color=RULE, lw=1, zorder=0); ax.axvline(0, color=RULE, lw=1, zorder=0)
    for _, e in E.iterrows():
        ax.plot([e.within_lo, e.within_hi], [e["between"]] * 2, color=COAST, lw=1.1, zorder=2); ax.plot([e.within] * 2, [e.between_lo, e.between_hi], color=COAST, lw=1.1, zorder=2)
    for k, c, l in (("same", PAL[3], "Same label"), ("different", "white", "Different labels"), ("both", PAL[6], "GNR$_a$ or GNR$_h$")):
        m = E.label.values == k; ax.scatter(E.within[m], E.between[m], s=70, color=c, edgecolors=INK, linewidths=1, zorder=4, label=l)
    for m in (sig,):
        ax.scatter(E.within[m], E.between[m], s=230, facecolors="none", edgecolors=PAL[0], linewidths=2.0, zorder=4)
    LAB = {("GNM", "INH4"): (.42, .97), ("GNM", "GNR"): (-.40, .90), ("INH4", "INO3"): (-.47, .66), ("GNRa", "DNRA"): (.42, -.40), ("GNR", "INH4"): (-.47, .05), ("GNM", "INO3"): (-.47, .22)}
    for _, e in E[sig | [(a, b) == ("GNM", "INH4") for a, b in zip(E.a, E.b)]].iterrows():
        p = LAB.get((e.a, e.b), (e.within + .06, e["between"] - .12))
        ax.annotate(f"{FLUX_TEX[e.a]}–{FLUX_TEX[e.b]}", xy=(e.within, e["between"]), xytext=p, ha="left", va="center", fontsize=FS, color=INK, zorder=5,
                    arrowprops=dict(arrowstyle="-", color=INK, lw=.8, shrinkA=1, shrinkB=7))
    ax.set_xlim(-.5, 1); ax.set_ylim(-.65, 1.05); ax_style(ax, "Correlation within studies", "Correlation between studies", n=0); ax.set_xticks([-.5, 0, .5, 1]); ax.set_yticks([-.5, 0, .5, 1])
    h, l = ax.get_legend_handles_labels(); h.append(Line2D([], [], ls="none", marker="o", ms=14, mfc="none", mec=PAL[0], mew=2)); l.append("Levels differ")
    outside_legend(ax, above=True, pad_pt=4, ncol=2, handles=h, labels=l, handletextpad=.1, columnspacing=1.2, labelspacing=.25)


def draw_d(fig, ss):
    """Share of the residual variance that lies between studies, with the share in the measured rates."""
    L = pd.read_csv(res("coupling_levels.csv")).set_index("flux").loc[FLUXES]; ax = fig.add_subplot(ss); y = np.arange(7)[::-1]
    ax.hlines(y, 100 * L.lo, 100 * L.hi, color=INK, lw=1.4, zorder=2); ax.scatter(100 * L.study_share, y, s=100, c=[FLUX_COL[f] for f in FLUXES], edgecolors=INK, linewidths=.9, zorder=3)
    ax.scatter(100 * L.study_share_raw, y, s=110, marker="|", color=INK, linewidths=2.2, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([FLUX_TEX[f] for f in FLUXES]); ax.set_xlim(0, 100); ax.set_ylim(-.6, 6.6); ax_style(ax, "Variance between studies (%)", None, n=0); ax.set_xticks([0, 25, 50, 75, 100])
    h = [Line2D([], [], ls="none", marker="o", ms=9, mfc="white", mec=INK, label="Residuals"), Line2D([], [], ls="none", marker="|", ms=10, color=INK, mec=INK, mew=2.2, label="Measured rates")]
    outside_legend(ax, above=True, pad_pt=4, ncol=2, handles=h, handletextpad=.1, columnspacing=1.2)


PAIRS = [("GNM", "INH4"), ("GNR", "INO3"), ("GNM", "GNR"), ("GNR", "INH4"), ("GNM", "INO3"), ("INH4", "INO3")]
SETS = [("Forest, analytical", PAL[3], "o"), ("Forest, Ntrace", PAL[3], "D"), ("Other ecosystems, analytical", PAL[6], "o"), ("Other ecosystems, Ntrace", PAL[6], "D")]


def draw_e(fig, ss):
    g = ss.subgridspec(2, 1, hspace=.10); n = len(PAIRS)
    for k, (col, lab) in enumerate((("within", "Within studies"), ("between", "Between studies"))):
        ax = fig.add_subplot(g[k])
        for i, (a, b) in enumerate(PAIRS):
            for j, (s, c, mk) in enumerate(SETS):
                r = SUB[(SUB.subset == s) & (((SUB.a == a) & (SUB.b == b)) | ((SUB.a == b) & (SUB.b == a)))].iloc[0]
                x = i + (j - 1.5) * .17
                ax.vlines(x, r[col + "_lo"], r[col + "_hi"], color=INK, lw=1.2, zorder=2)
                ax.scatter(x, r[col], s=75, marker=mk, color=c, edgecolors=INK, linewidths=.9, zorder=3, label=s.replace("Other ecosystems", "Other") if i == 0 else None)
            if i:
                ax.axvline(i - .5, color=RULE, lw=1, zorder=0)
        ax.axhline(0, color=MUTED, lw=1, ls="--", zorder=0)
        ax.set_xticks(range(n)); ax.set_xlim(-.5, n - .5); ax.set_ylim(-.7, 1.02)
        ax_style(ax, None, lab, n=0); ax.set_yticks([-.5, 0, .5, 1])
        if k:
            ax.set_xticklabels([f"{FLUX_TEX[a]}–{FLUX_TEX[b]}" for a, b in PAIRS])
        else:
            ax.set_xticklabels([]); outside_legend(ax, above=True, pad_pt=6, ncol=4, handletextpad=.1, columnspacing=1.5)


if __name__ == "__main__":
    fig = publication_figure((MAIN_W, 13.4))
    G = fig.add_gridspec(3, 1, height_ratios=[4.15, 4.05, 4.5], left=0.03, right=0.992, bottom=0.02, top=0.985, hspace=0.08)
    g, h = G[0].subgridspec(1, 2, wspace=0.10), G[1].subgridspec(1, 2, width_ratios=[1.25, 1], wspace=0.12)
    for ss, l, d in ((g[0], "a", draw_a), (g[1], "b", draw_b), (h[0], "c", draw_c), (h[1], "d", draw_d), (G[2], "e", draw_e)):
        draw_panel(fig, ss, l, d)
    save(fig, "Fig_06", main=True)
