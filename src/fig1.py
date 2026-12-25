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
AREA = lambda n: 16 + 5.5 * np.minimum(n, 24)
size = AREA(site.n.values)


def points(ax, sc=1.0):
    ax.scatter(px[~has], py[~has], s=size[~has] * sc, facecolors="white", edgecolors=MUTED, linewidths=0.8, zorder=3)
    o = np.argsort(-size[has])
    ax.scatter(px[has][o], py[has][o], s=size[has][o] * sc, c=COL[has][o], edgecolors=INK, linewidths=0.5, zorder=4, gid="palette_bivariate")


def draw_key(fig, ss):
    ax = fig.add_subplot(ss); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); kw = dict(facecolors="white", clip_on=False)
    for y, n in zip((.95, .86, .75), (1, 6, 24)):
        ax.scatter([.10], [y], s=AREA(n), edgecolors=INK, lw=.7, **kw); txt(ax, .24, y, f"{n} sample" + ("s" if n > 1 else ""), va="center")
    ax.scatter([.10], [.60], s=60, edgecolors=MUTED, lw=.8, **kw); txt(ax, .24, .60, "GNM or\nGNR missing", va="center", linespacing=1.1)
    bivariate_key(ax, [.30, .13, .62, .32], "GNM rank", "GNR:GNM rank")


def draw_a(fig, ss):
    ax = fig.add_subplot(ss); basemap(ax); points(ax)
    ax.set_xlim(map_proj(-172, 0)[0], map_proj(180, 0)[0]); ax.set_ylim(map_proj(0, -56)[1], map_proj(0, 81.5)[1])
    x, y = ax.get_xlim(), ax.get_ylim(); assert ((px > x[0]) & (px < x[1]) & (py > y[0]) & (py < y[1])).all()
    for _, ext in INSETS:
        x0, y0, w, h = inset_frame(*ext); ax.plot([x0, x0 + w, x0 + w, x0, x0], [y0, y0, y0 + h, y0 + h, y0], color=MUTED, lw=.9, zorder=5)
    txt(ax, .60, .01, f"{len(df):,} samples · {df.study.nunique()} studies · {len(site)} sites", transform=ax.transAxes, ha="center", va="bottom")


ASPECT = 1.95


def inset_frame(lon0, lon1, lat0, lat1):
    """Lower left corner, width and height of a regional map with a common aspect ratio."""
    xs, ys = map_proj([lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1]); w = max(max(xs) - min(xs), (max(ys) - min(ys)) * ASPECT); h = w / ASPECT
    return (min(xs) + max(xs) - w) / 2, (min(ys) + max(ys) - h) / 2, w, h


def draw_insets(fig, ss):
    g = ss.subgridspec(1, 3, wspace=.06)
    for k, (name, ext) in enumerate(INSETS):
        z = fig.add_subplot(g[k]); basemap(z, extent=ext); z.set_gid(None); x0, y0, w, h = inset_frame(*ext)
        z.set_xlim(x0, x0 + w); z.set_ylim(y0, y0 + h); z.set_aspect("auto"); points(z, 1.25)
        for sp in z.spines.values():
            sp.set_visible(True); sp.set_color(MUTED); sp.set_linewidth(.9)
        txt(z, 0, 1.02, name, transform=z.transAxes, va="bottom")


ROWS = ["GNM", "GNR", "INH4", "INO3", "GNRa", "GNRh", "DNRA"]


def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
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
        txt(ax, (e0 + e1) / 2 - .5, -0.68, a[e0], ha="center", va="bottom")
    ax.set_xticks([0, 100, 200, 300]); ax.set_xlabel("Studies, by calculation approach", fontsize=FS, labelpad=5, ha="left", x=0)
    ax.tick_params(length=4, width=1.0, labelsize=FS)
    for s in ax.spines.values():
        s.set_linewidth(1.0); s.set_color(INK)
    line_colorbar(fig, ax, im, "Quantified share of a study's samples", "0", "1", y=-.31, x=.84, w=.13, h=.085)


def draw_c(fig, ss):
    b = fig.add_subplot(ss); nd, nz = np.isfinite(Y).sum(0), ZERO.sum(0); i = [FLUXES.index(f) for f in ROWS]; y = np.arange(K)[::-1]
    b.barh(y, nd[i], color=PAL[3], edgecolor=INK, linewidth=0.8, height=0.66, label="Quantified")
    b.barh(y, nz[i], left=nd[i], color=PAL[4], edgecolor=INK, linewidth=0.8, height=0.66, label="Reported as zero")
    for yy, v in zip(y, nd[i] + nz[i]):
        txt(b, v + 35, yy, f"{v:,}", va="center")
    ax_style(b, "Number of rates", None, n=0); b.set_yticks(y); b.set_yticklabels([FLUX_TEX[f] for f in ROWS]); b.set_xlim(0, 1700); b.set_xticks([0, 500, 1000, 1500]); b.set_ylim(-.6, K - .4)
    b.legend(loc="lower right", bbox_to_anchor=(1.03, .0), handlelength=1, handletextpad=.4, labelspacing=.3, borderaxespad=0)


def draw_d(fig, ss):
    from matplotlib.path import Path as MP
    ax = fig.add_subplot(ss); ax.set_xlim(-2.55, 6.35); ax.set_ylim(-2.35, 2.35); ax.axis("off"); ax.set_aspect("equal"); ax.set_anchor("W")
    P = {"ON": (-2.05, 0), "NH4": (0, 0), "NO3": (2.05, 0)}; r = 0.47; q = r * np.sqrt(.5)
    arc = {"GNM": ("ON", "NH4", 1), "GNRa": ("NH4", "NO3", 1), "INH4": ("NH4", "ON", -1), "DNRA": ("NO3", "NH4", -1)}
    for f, (a, b, s) in arc.items():
        (x0, y0), (x1, y1) = P[a], P[b]; d = np.sign(x1 - x0)
        ax.add_patch(FancyArrowPatch((x0 + d * q, y0 + s * q), (x1 - d * q, y1 + s * q), arrowstyle="-|>", mutation_scale=17, lw=4, color=FLUX_COL[f], connectionstyle="arc3,rad=-0.42", shrinkA=0, shrinkB=0, zorder=3))
        txt(ax, (x0 + x1) / 2, s * 0.78, FLUX_TEX[f], ha="center", va="bottom" if s > 0 else "top")
    for f, a, b, s in (("GNRh", "ON", "NO3", 1), ("INO3", "NO3", "ON", -1)):
        x0, x1 = P[a][0], P[b][0]; h = 1.72
        ax.add_patch(FancyArrowPatch(path=MP([(x0, s * r), (x0, s * (r + h)), (x1, s * (r + h)), (x1, s * r)], [1, 4, 4, 4]), arrowstyle="-|>", mutation_scale=17, lw=4, color=FLUX_COL[f], zorder=2))
        txt(ax, 0, s * (r + 0.75 * h + 0.09), FLUX_TEX[f], ha="center", va="bottom" if s > 0 else "top")
    for k, lab, col in (("ON", "Org\nN", "white"), ("NH4", "NH$_4^+$", PAL[6]), ("NO3", "NO$_3^-$", PAL[1])):
        ax.add_patch(Circle(P[k], r, facecolor=col, edgecolor=INK, linewidth=1.2, zorder=5)); txt(ax, *P[k], lab, ha="center", va="center", zorder=6, linespacing=0.95)
    for y, a, b in ((1.25, "$^{15}$NH$_4^+$ label", "GNM, I$_{NH4}$"), (0, "$^{15}$NO$_3^-$ label", "GNR, I$_{NO3}$, DNRA"), (-1.25, "Both labels", "GNR$_a$, GNR$_h$ (sum: GNR)")):
        txt(ax, 3.0, y + .12, a, va="baseline", color=MUTED); txt(ax, 3.0, y - .38, b, va="baseline")


if __name__ == "__main__":
    fig = publication_figure((MAIN_W, 13.7))
    G = fig.add_gridspec(4, 1, height_ratios=[4.25, 2.25, 2.95, 3.05], left=0.03, right=0.992, bottom=0.02, top=0.985, hspace=0.11)
    g0 = G[0].subgridspec(1, 2, width_ratios=[1, 5.5], wspace=0.02); g = G[3].subgridspec(1, 2, width_ratios=[1, 1.32], wspace=0.12)
    draw_panel(fig, g0[0], "a", draw_key); draw_panel(fig, g0[1], "", draw_a); draw_panel(fig, G[1], "", draw_insets); draw_panel(fig, G[2], "b", draw_b)
    draw_panel(fig, g[0], "c", draw_c); draw_panel(fig, g[1], "d", draw_d)
    save(fig, "Fig_01", main=True)
