# -*- coding: utf-8 -*-
"""Fig. 2: the two-level coupling model, the information it can be given and the tests."""
import illus as I
from figkit import *
from figkit import _arrow

setup()


def canvas(fig, ss, w, h):
    ax = fig.add_subplot(ss); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_aspect("equal"); ax.axis("off"); ax.set_gid("fixed_aspect"); return ax


def mid(ax, x, y, s, **kw):
    txt(ax, x, y, s, ha="center", va=kw.pop("va", "center"), linespacing=1.15, **kw)


def draw_a(fig, ss):
    """Upper row: covariate prediction. Lower row: residuals of the measured rates update it."""
    ax = canvas(fig, ss, 12, 7.3)
    I.soil_monolith(ax, .85, 6.35, 1.25); I.globe(ax, 2.15, 6.70, .50, lon0=20, lat0=25); mid(ax, 1.45, 5.30, "Covariates x", va="top")
    I.card(ax, 4.0, 6.30, 3.35, .95, PAL[1], r=.10); mid(ax, 5.675, 6.775, "CatBoost + random\nforest per flux")
    I.card(ax, 4.0, 5.05, 3.35, .95, PAL[3], r=.10); mid(ax, 5.675, 5.525, "CatBoost on all\nfluxes together")
    _arrow(ax, (2.85, 6.35), (3.92, 6.75)); _arrow(ax, (2.85, 6.05), (3.92, 5.60))
    I.card(ax, 8.75, 5.60, 3.15, 1.10, PAL[6], r=.10); mid(ax, 10.325, 6.15, "Covariate\nprediction $\\mu_k$(x)")
    _arrow(ax, (7.42, 6.75), (8.67, 6.38)); _arrow(ax, (7.42, 5.55), (8.67, 5.95))
    I.ncycle(ax, 1.45, 2.95, 1.55, measured=["GNM", "INH4", "INO3"], gnr_total=True); mid(ax, 1.45, 1.85, "Measured rates y", va="top")
    _arrow(ax, (2.90, 2.95), (3.92, 2.95)); I.card(ax, 4.0, 2.40, 2.45, 1.10, LIGHT, r=.10); mid(ax, 5.225, 2.95, "Residuals\n$r_o = y_o - \\mu_o$")
    ax.plot([10.325, 10.325, 5.225], [5.52, 4.50, 4.50], color=INK, lw=1.6, zorder=2); _arrow(ax, (5.225, 4.50), (5.225, 3.58))
    _arrow(ax, (10.325, 4.50), (10.325, 3.68))
    _arrow(ax, (6.52, 2.95), (8.67, 2.95)); I.card(ax, 8.75, 2.30, 3.15, 1.30, LIGHT, r=.10)
    mid(ax, 10.325, 3.27, "Conditional mean"); mid(ax, 10.325, 2.66, "$\\hat{r}_t = C_{to}\\,C_{oo}^{-1}\\,r_o$")
    I.two_level(ax, 7.55, 1.10, 1.45, gap=.46); txt(ax, 6.45, 1.50, "$\\Sigma_b$  between studies", ha="right", va="center"); txt(ax, 6.45, .62, "$\\Sigma_\\varepsilon$  within studies", ha="right", va="center")
    _arrow(ax, (8.75, 1.45), (9.55, 2.22)); _arrow(ax, (10.90, 2.22), (10.90, 1.72))
    I.densities(ax, 10.90, 1.25, 1.75); mid(ax, 10.90, .78, "Unmeasured rate\nwith interval", va="top")


def labels(ax, centres, lab, y=.60):
    for x, l in zip(centres, lab):
        for j, t in enumerate(l.split("\n")):
            txt(ax, x, y - .34 * j, t, ha="center", va="baseline")


def draw_b(fig, ss):
    ax = canvas(fig, ss, 12, 2.75); c = [1.5, 4.5, 7.5, 10.5]; cy = 1.90
    I.soil_monolith(ax, c[0] - .36, cy - .05, 1.20); I.globe(ax, c[0] + .80, cy + .10, .46, lon0=20, lat0=22)
    I.ncycle(ax, c[1], cy, 1.5, measured=["GNM"], gnr_total=True); I.ncycle(ax, c[2], cy, 1.5, measured=FLUXES); I.vial_rack(ax, c[3], cy - .05, 1.65, n=5, filled=(1, 3))
    labels(ax, c, ["Covariates only\nclimate, soil, site", "+ selected fluxes\ne.g. GNM and GNR", "+ all other fluxes\nthat were measured", "+ calibration samples\ntarget in 1–5 samples"])


def draw_c(fig, ss):
    """What is held out in each test."""
    ax = canvas(fig, ss, 12, 2.45); c = [1.0, 3.35, 5.85, 8.5, 11.0]; cy = 1.68; g = cy - .50
    I.die(ax, c[0], cy, 1.75); I.doc_stack(ax, c[1], cy, 2.1); I.globe(ax, c[2], cy, .60, lon0=95, lat0=28, highlight=(60, 145, 5, 55))
    I.tree(ax, c[3] - .80, g, 2.2); I.conifer(ax, c[3] - .36, g, 2.2); I.grass(ax, c[3] + .16, g, 2.2, seed=1); I.crop(ax, c[3] + .78, g, 2.2); I.ground(ax, c[3] - 1.1, c[3] + 1.1, g); I.calendar(ax, c[4], cy, 2.3)
    labels(ax, c, ["Random samples\nof any study", "New studies\nat other sites", "Withheld regions\none at a time", "Withheld ecosystems\none at a time", "Later studies\nafter 2015 or 2018"])


if __name__ == "__main__":
    fig = publication_figure((MAIN_W, 12.8))
    G = fig.add_gridspec(3, 1, height_ratios=[7.1, 2.75, 2.45], left=0.03, right=0.992, bottom=0.02, top=0.985, hspace=0.05)
    for k, d in enumerate((draw_a, draw_b, draw_c)):
        draw_panel(fig, G[k], "abc"[k], d)
    save(fig, "Fig_02", main=True)
