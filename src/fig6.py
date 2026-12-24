# -*- coding: utf-8 -*-
"""Fig. 6: how the residual rates vary together within and between studies."""
from figkit import *

setup()
E = pd.read_csv(res("coupling_pairs.csv")); SUB = pd.read_csv(res("coupling_cross.csv"))
POS, NEG = PAL[0], PAL[1]
NODE = {"GNM": (1.0, 0.85), "INH4": (1.0, -0.85), "GNRa": (3.0, 0.85), "DNRA": (3.0, -0.85), "GNRh": (2.0, 2.05), "INO3": (2.0, -2.05), "GNR": (3.85, 2.05)}
SHIFT = {("GNR", "DNRA"): .60, ("GNM", "GNR"): .66, ("GNR", "INO3"): .57, ("GNM", "INO3"): .62, ("GNRh", "DNRA"): .22, ("GNR", "INH4"): .30, ("GNRh", "INH4"): .30, ("GNM", "DNRA"): .35, ("INH4", "INO3"): .5, ("GNRa", "INH4"): .62}


def short(v):
    s = f"{0.0 if abs(v) < .005 else v:.2f}"
    return s.replace("0.", ".", 1).replace("-", "−")


def network(ax, col, label_min):
    ax.set_xlim(0.2, 4.6); ax.set_ylim(-2.95, 2.75); ax.axis("off")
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
        ax.scatter([x], [y], s=1750, color=FLUX_COL[f], edgecolors=INK, linewidths=1.2, zorder=7); ax.text(x, y, FLUX_TEX[f], ha="center", va="center", fontsize=FS, color=INK, zorder=8)


def draw_a(fig, ss):
    ax = fig.add_subplot(ss); network(ax, "within", .25); txt(ax, .5, 1.0, "Within studies", transform=ax.transAxes, ha="center", va="bottom")


def draw_b(fig, ss):
    ax = fig.add_subplot(ss); network(ax, "between", .45); txt(ax, .5, 1.0, "Between studies", transform=ax.transAxes, ha="center", va="bottom")


def draw_c(fig, ss):
    ax = fig.add_subplot(ss); sig = ((E.diff_lo > 0) | (E.diff_hi < 0)).values
    ax.plot([-1, 1], [-1, 1], color=INK, lw=1.1, ls="--", zorder=1); ax.axhline(0, color=RULE, lw=1, zorder=0); ax.axvline(0, color=RULE, lw=1, zorder=0)
    for _, e in E.iterrows():
        ax.plot([e.within_lo, e.within_hi], [e["between"]] * 2, color=COAST, lw=1.1, zorder=2); ax.plot([e.within] * 2, [e.between_lo, e.between_hi], color=COAST, lw=1.1, zorder=2)
    for m, s, c, l in ((~sig & E.same_label.values, 70, PAL[3], "Same label"), (~sig & ~E.same_label.values, 70, "white", "Other label")):
        ax.scatter(E.within[m], E.between[m], s=s, color=c, edgecolors=INK, linewidths=1, zorder=3, label=l)
    for m, c in ((sig & E.same_label.values, PAL[3]), (sig & ~E.same_label.values, "white")):
        ax.scatter(E.within[m], E.between[m], s=70, color=c, edgecolors=INK, linewidths=1, zorder=4)
        ax.scatter(E.within[m], E.between[m], s=230, facecolors="none", edgecolors=PAL[0], linewidths=2.0, zorder=4)
    LAB = {("GNM", "INH4"): (.42, .97), ("GNM", "GNR"): (-.40, .90), ("INH4", "INO3"): (-.47, .66), ("GNRa", "DNRA"): (.42, -.40), ("GNR", "INH4"): (-.47, .05), ("GNM", "INO3"): (-.47, .22)}
    for _, e in E[sig | [(a, b) == ("GNM", "INH4") for a, b in zip(E.a, E.b)]].iterrows():
        p = LAB.get((e.a, e.b), (e.within + .06, e["between"] - .12))
        ax.annotate(f"{FLUX_TEX[e.a]}–{FLUX_TEX[e.b]}", xy=(e.within, e["between"]), xytext=p, ha="left", va="center", fontsize=FS, color=INK, zorder=5,
                    arrowprops=dict(arrowstyle="-", color=INK, lw=.8, shrinkA=1, shrinkB=7))
    ax.set_xlim(-.5, 1); ax.set_ylim(-.7, 1.05); ax_style(ax, "Correlation within studies", "Correlation between studies", n=0); ax.set_xticks([-.5, 0, .5, 1]); ax.set_yticks([-.5, 0, .5, 1])
    h, l = ax.get_legend_handles_labels(); h.append(Line2D([], [], ls="none", marker="o", ms=14, mfc="none", mec=PAL[0], mew=2)); l.append("Levels differ")
    ax.legend(handles=h, labels=l, loc="lower left", bbox_to_anchor=(-.03, .015), fontsize=FS, handletextpad=.1, labelspacing=.25, borderaxespad=0, frameon=False)


PAIRS = [("GNM", "INH4"), ("GNR", "INO3"), ("GNM", "GNR"), ("GNR", "INH4"), ("GNM", "INO3"), ("INH4", "INO3")]
SETS = [("Forest, analytical", PAL[3], "o"), ("Forest, Ntrace", PAL[3], "D"), ("Other ecosystems, analytical", PAL[6], "o"), ("Other ecosystems, Ntrace", PAL[6], "D")]


def draw_d(fig, ss):
    g = ss.subgridspec(2, 1, hspace=.10); n = len(PAIRS)
    for k, (col, lab) in enumerate((("within", "Within studies"), ("between", "Between studies"))):
        ax = fig.add_subplot(g[k])
        for i, (a, b) in enumerate(PAIRS):
            for j, (s, c, mk) in enumerate(SETS):
                r = SUB[(SUB.subset == s) & (((SUB.a == a) & (SUB.b == b)) | ((SUB.a == b) & (SUB.b == a)))].iloc[0]
                x = i + (j - 1.5) * .17
                ax.vlines(x, r[col + "_lo"], r[col + "_hi"], color=INK, lw=1.2, zorder=2)
                ax.scatter(x, r[col], s=75, marker=mk, color=c, edgecolors=INK, linewidths=.9, zorder=3, label=s if i == 0 else None)
            if i:
                ax.axvline(i - .5, color=RULE, lw=1, zorder=0)
        ax.axhline(0, color=MUTED, lw=1, ls="--", zorder=0)
        ax.set_xticks(range(n)); ax.set_xlim(-.5, n - .5); ax.set_ylim(-.7, 1.02)
        ax_style(ax, None, lab, n=0); ax.set_yticks([-.5, 0, .5, 1])
        if k:
            ax.set_xticklabels([f"{FLUX_TEX[a]}–{FLUX_TEX[b]}" for a, b in PAIRS])
        else:
            ax.set_xticklabels([]); outside_legend(ax, above=True, pad_pt=6, ncol=4, handletextpad=.1, columnspacing=1.2)


if __name__ == "__main__":
    fig = publication_figure((16.8, 14.6))
    G = fig.add_gridspec(2, 1, height_ratios=[6.3, 6.6], left=0.045, right=0.985, bottom=0.03, top=0.985, hspace=0.16)
    g = G[0].subgridspec(1, 3, width_ratios=[1.0, 1.0, 1.05], wspace=0.14)
    for k, (l, d) in enumerate((("a", draw_a), ("b", draw_b), ("c", draw_c))):
        draw_panel(fig, g[k], l, d)
    draw_panel(fig, G[1], "d", draw_d)
    save(fig, "Fig_06")
