# -*- coding: utf-8 -*-
"""Fig. 2: the two-level coupling model and the information it can be given."""
import illus as I
from figkit import *
from figkit import _arrow

setup()


def draw_a(fig, ss):
    ax = fig.add_subplot(ss); ax.set_xlim(-0.1, 20.2); ax.set_ylim(0.25, 4.5); ax.set_aspect("equal"); ax.axis("off"); ax.set_gid("fixed_aspect")
    I.soil_monolith(ax, 0.82, 3.38, 0.88); I.globe(ax, 1.80, 3.62, 0.36, lon0=20, lat0=25)
    txt(ax, 1.25, 2.55, "Covariates x", ha="center", va="top")
    I.ncycle(ax, 1.25, 1.36, 1.0, measured=["GNM", "INH4", "INO3"], gnr_total=True)
    txt(ax, 1.25, 0.66, "Measured rates y", ha="center", va="top")
    I.card(ax, 3.3, 3.42, 3.1, 0.86, PAL[1], r=0.10); txt(ax, 4.85, 3.85, "CatBoost + random\nforest per flux", ha="center", va="center", linespacing=1.12)
    I.card(ax, 3.3, 2.32, 3.1, 0.86, PAL[3], r=0.10); txt(ax, 4.85, 2.75, "CatBoost on all\nfluxes together", ha="center", va="center", linespacing=1.12)
    _arrow(ax, (2.30, 3.42), (3.25, 3.79)); _arrow(ax, (2.30, 3.22), (3.25, 2.79))
    I.card(ax, 7.3, 2.85, 2.2, 0.92, PAL[6], r=0.10); txt(ax, 8.40, 3.31, "Covariate\nprediction $\\mu_k$(x)", ha="center", va="center", linespacing=1.1)
    _arrow(ax, (6.45, 3.79), (7.25, 3.45)); _arrow(ax, (6.45, 2.79), (7.25, 3.15))
    _arrow(ax, (9.55, 3.31), (10.35, 3.31))
    I.two_level(ax, 11.6, 3.30, 1.30, gap=0.46)
    txt(ax, 11.6, 4.10, "$\\Sigma_b$  between studies", ha="center", va="bottom"); txt(ax, 11.6, 2.52, "$\\Sigma_\\varepsilon$  within studies", ha="center", va="top")
    _arrow(ax, (12.95, 3.31), (13.7, 3.31))
    I.card(ax, 13.75, 2.62, 3.5, 1.38, LIGHT, r=0.10)
    txt(ax, 15.5, 3.63, "Conditional mean", ha="center", va="center"); txt(ax, 15.5, 3.05, "$\\hat{r}_t = C_{to}\\,C_{oo}^{-1}\\,r_o$", ha="center", va="center")
    ax.plot([2.30, 15.5], [1.36, 1.36], color=INK, lw=1.6, zorder=4); _arrow(ax, (15.5, 1.36), (15.5, 2.57))
    txt(ax, 8.9, 1.24, "residuals $r_o = y_o - \\mu_o$ of the measured rates: other fluxes, calibration samples", ha="center", va="top")
    _arrow(ax, (17.3, 3.31), (18.0, 3.31)); I.densities(ax, 19.05, 3.38, 1.75)
    txt(ax, 19.05, 2.80, "Unmeasured rate\nwith interval", ha="center", va="top", linespacing=1.12)


def draw_b(fig, ss):
    ax = fig.add_subplot(ss); st = 3.9; ax.set_xlim(0, 4 * st + 0.2); ax.set_ylim(0.0, 2.75); ax.set_aspect("equal"); ax.axis("off"); ax.set_gid("fixed_aspect")
    c = [st * (k + .5) for k in range(4)]; cy = 1.72
    I.soil_monolith(ax, c[0] - 0.30, cy - 0.05, 1.15); I.globe(ax, c[0] + 0.72, cy + 0.12, 0.42, lon0=20, lat0=22)
    I.ncycle(ax, c[1], cy, 1.35, measured=["GNM"], gnr_total=True)
    I.ncycle(ax, c[2], cy, 1.35, measured=FLUXES)
    I.vial_rack(ax, c[3], cy - 0.05, 1.55, n=5, filled=(1, 3))
    lab = ["Covariates only\nclimate, soil, site", "+ selected fluxes\ne.g. GNM and GNR", "+ all other fluxes\nfull $^{15}$N tracing", "+ calibration samples\ntarget flux in 1–5 samples"]
    for x, l in zip(c, lab):
        for j, t in enumerate(l.split("\n")):
            txt(ax, x, 0.62 - 0.33 * j, t, ha="center", va="baseline")


if __name__ == "__main__":
    fig = publication_figure((16.8, 7.2))
    G = fig.add_gridspec(2, 1, height_ratios=[4.0, 2.75], left=0.03, right=0.985, bottom=0.03, top=0.97, hspace=0.12)
    draw_panel(fig, G[0], "a", draw_a); draw_panel(fig, G[1], "b", draw_b)
    save(fig, "Fig_02")
