# -*- coding: utf-8 -*-
"""Fig. 1: where gross N fluxes have been measured, which of them, and what they are."""
from figkit import *

setup()
df, X, Y, ZERO = load_base()
K = len(FLUXES)
L = pd.DataFrame(Y, columns=FLUXES)
site = df.assign(g=L.GNM.values, r=(L.GNR - L.GNM).values).groupby("site").agg(lon=("LONDD", "mean"), lat=("LATDD", "mean"), n=("ID", "size"), g=("g", "mean"), r=("r", "mean")).reset_index()
has = (site.g.notna() & site.r.notna()).values
COL = np.full((len(site), 3), np.nan); COL[has] = bivariate(rank01(site.g.values)[has], rank01(site.r.values)[has])
px, py = map_proj(site.lon.values, site.lat.values)
size = 20 + 7 * np.minimum(site.n.values, 24)


def points(ax, sc=1.0):
    ax.scatter(px[~has], py[~has], s=size[~has] * sc, facecolors="white", edgecolors=MUTED, linewidths=0.8, zorder=3)
    o = np.argsort(-size[has])
    ax.scatter(px[has][o], py[has][o], s=size[has][o] * sc, c=COL[has][o], edgecolors=INK, linewidths=0.5, zorder=4, gid="palette_bivariate")


def draw_a(fig, ss):
    ax = map_with_insets(fig, ss, points)
    bivariate_key(ax, [.055, .06, .10, .19], "GNM rank", "GNR:GNM rank")
    for n, y in zip([1, 6, 24], [.47, .42, .36]):
        ax.scatter([.045], [y], s=20 + 7 * n, transform=ax.transAxes, facecolors="white", edgecolors=INK, lw=.7)
        txt(ax, .068, y, f"{n} sample" + ("s" if n > 1 else ""), transform=ax.transAxes, va="center")
    ax.scatter([.045], [.52], s=48, transform=ax.transAxes, facecolors="white", edgecolors=MUTED, lw=.8)
    txt(ax, .068, .52, "GNM or GNR missing", transform=ax.transAxes, va="center")
    txt(ax, .97, .03, f"{len(df):,} samples · {df.study.nunique()} studies · {len(site)} sites", transform=ax.transAxes, ha="right", va="bottom")


ROWS = ["GNM", "GNR", "INH4", "INO3", "GNRa", "GNRh", "DNRA"]


def draw_b(fig, ss):
    g = ss.subgridspec(2, 2, width_ratios=[1, 0.22], height_ratios=[1, 0.07], wspace=0.05, hspace=0.80)
    ax = fig.add_subplot(g[0, 0])
    det = pd.DataFrame(np.isfinite(Y).astype(float), columns=FLUXES).assign(study=df.study.values, a=df.Approach.values)
    M = det.groupby("study")[FLUXES].mean()
    ap = det.groupby("study").a.first().replace({"Anal Solut": "Analytical solution", "Tietema model": "FLUAZ"})
    o = pd.DataFrame(dict(a=ap.map({"Analytical solution": 0, "FLUAZ": 1, "Ntrace": 2}), k=-(M > 0).sum(1), s=-M.sum(1))).sort_values(["a", "k", "s"]).index
    im = ax.imshow(M.loc[o, ROWS].T.values, cmap=SEQ_TEAL, vmin=0, vmax=1, aspect="auto", interpolation="nearest"); im.set_gid("numeric_map")
    ax.set_yticks(range(K)); ax.set_yticklabels([FLUX_TEX[f] for f in ROWS])
    a = ap.loc[o].values
    ed = [0] + [i for i in range(1, len(a)) if a[i] != a[i - 1]] + [len(a)]
    for e0, e1 in zip(ed[:-1], ed[1:]):
        if e0:
            ax.axvline(e0 - .5, color=INK, lw=1.2)
        txt(ax, (e0 + e1) / 2 - .5, -0.72, a[e0], ha="center", va="bottom")
    ax.set_xticks([0, 100, 200, 300]); ax.set_xlabel("Studies, by calculation approach", fontsize=FS)
    ax.tick_params(length=4, width=1.0, labelsize=FS)
    for s in ax.spines.values():
        s.set_linewidth(1.0); s.set_color(INK)
    b = fig.add_subplot(g[0, 1], sharey=ax)
    nd, nz = np.isfinite(Y).sum(0), ZERO.sum(0); i = [FLUXES.index(f) for f in ROWS]
    b.barh(range(K), nd[i], color=PAL[3], edgecolor=INK, linewidth=0.8, height=0.66)
    b.barh(range(K), nz[i], left=nd[i], color=PAL[4], edgecolor=INK, linewidth=0.8, height=0.66)
    for y, v in enumerate(nd[i] + nz[i]):
        txt(b, v + 40, y, f"{v:,}", va="center")
    b.tick_params(axis="y", left=False, labelleft=False); b.set_xlim(0, 2150); b.set_xticks([0, 1000]); b.set_xlabel("Rates", fontsize=FS)
    for s in ("top", "right", "left"):
        b.spines[s].set_visible(False)
    b.spines["bottom"].set_bounds(0, 1500); b.tick_params(axis="x", length=4, width=1.0, labelsize=FS)
    hcolorbar(fig, fig.add_subplot(g[1, 0]), im, "Share of a study's samples with a quantified rate", [0, 0.5, 1])
    c = fig.add_subplot(g[1, 1]); c.axis("off")
    c.scatter([0.05], [0.5], s=90, marker="s", color=PAL[4], edgecolors=INK, linewidths=0.8, transform=c.transAxes, clip_on=False)
    txt(c, 0.17, 0.5, "Reported zero", transform=c.transAxes, va="center")


def draw_c(fig, ss):
    from matplotlib.path import Path as MP
    ax = fig.add_subplot(ss); ax.set_xlim(-2.75, 2.75); ax.set_ylim(-2.35, 2.2); ax.axis("off"); ax.set_aspect("equal"); ax.set_gid("fixed_aspect")
    P = {"ON": (-2.05, 0), "NH4": (0, 0), "NO3": (2.05, 0)}; r = 0.42; q = r * np.sqrt(.5)
    arc = {"GNM": ("ON", "NH4", 1), "GNRa": ("NH4", "NO3", 1), "INH4": ("NH4", "ON", -1), "DNRA": ("NO3", "NH4", -1)}
    for f, (a, b, s) in arc.items():
        (x0, y0), (x1, y1) = P[a], P[b]; d = np.sign(x1 - x0)
        ax.add_patch(FancyArrowPatch((x0 + d * q, y0 + s * q), (x1 - d * q, y1 + s * q), arrowstyle="-|>", mutation_scale=20, lw=5, color=FLUX_COL[f], connectionstyle="arc3,rad=-0.42", shrinkA=0, shrinkB=0, zorder=3))
        txt(ax, (x0 + x1) / 2, s * 0.80, FLUX_TEX[f], ha="center", va="bottom" if s > 0 else "top")
    for f, a, b, s in (("GNRh", "ON", "NO3", 1), ("INO3", "NO3", "ON", -1)):
        x0, x1 = P[a][0], P[b][0]; h = 1.85
        ax.add_patch(FancyArrowPatch(path=MP([(x0, s * r), (x0, s * (r + h)), (x1, s * (r + h)), (x1, s * r)], [1, 4, 4, 4]), arrowstyle="-|>", mutation_scale=20, lw=5, color=FLUX_COL[f], zorder=2))
        txt(ax, 0, s * (r + 0.75 * h + 0.09), FLUX_TEX[f], ha="center", va="bottom" if s > 0 else "top")
    for k, lab, col in (("ON", "Org N", "white"), ("NH4", "NH$_4^+$", PAL[6]), ("NO3", "NO$_3^-$", PAL[1])):
        ax.add_patch(Circle(P[k], r, facecolor=col, edgecolor=INK, linewidth=1.4, zorder=5)); txt(ax, *P[k], lab, ha="center", va="center", zorder=6, linespacing=0.95)
    txt(ax, 0, -2.28, "$^{15}$NH$_4^+$ label: GNM, I$_{NH4}$\n$^{15}$NO$_3^-$ label: GNR, I$_{NO3}$, DNRA\nBoth labels: GNR$_a$, GNR$_h$ (sum: GNR)", ha="center", va="top", linespacing=1.35)


if __name__ == "__main__":
    fig = publication_figure((16.8, 12.6))
    G = fig.add_gridspec(2, 1, height_ratios=[6.4, 4.9], left=0.045, right=0.985, bottom=0.03, top=0.985, hspace=0.15)
    g = G[1].subgridspec(1, 2, width_ratios=[1.75, 1], wspace=0.16)
    draw_panel(fig, G[0], "a", draw_a); draw_panel(fig, g[0], "b", draw_b); draw_panel(fig, g[1], "c", draw_c)
    save(fig, "Fig_01")
