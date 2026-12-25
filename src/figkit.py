# -*- coding: utf-8 -*-
"""Shared drawing helpers: palette, axis style, panel alignment, maps and heatmaps."""
import json
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_rgba_array
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.text import Text
from matplotlib.transforms import Bbox

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STYLE_COLORS = {"ink": "#30343B", "muted": "#6F7782", "light": "#F3F5F7"}
PALETTE = ["#DF9E9B", "#99BADF", "#D8E7CA", "#99CDCE", "#999ACD", "#FFD0E9", "#F6D58B", "#C7A3CC"]


def configure_publication_style():
    plt.rcParams.update({"axes.unicode_minus": True, "figure.dpi": 160, "savefig.dpi": 600, "axes.linewidth": 1.7, "xtick.major.size": 7.2,
                         "ytick.major.size": 7.2, "xtick.major.width": 1.55, "ytick.major.width": 1.55, "pdf.fonttype": 42, "ps.fonttype": 42})


def style_axis(ax, xlabel=None, ylabel=None, tick_size=13, label_size=13):
    ax.grid(False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("bottom", "left"):
        ax.spines[s].set_visible(True); ax.spines[s].set_color(STYLE_COLORS["ink"]); ax.spines[s].set_linewidth(1.5)
    ax.tick_params(axis="both", which="major", colors=STYLE_COLORS["ink"], width=1.4, length=6, direction="out", labelsize=tick_size)
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=label_size, labelpad=6)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=label_size, labelpad=6)


def numeric_ticks(ax, x=True, y=True, n=5):
    from matplotlib.ticker import MaxNLocator
    if x:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=n))
    if y:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=n))


FIGDIR = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
BASEMAP = os.path.join(ROOT, "basemap")
QA = os.path.join(FIGDIR, "_preview")
INK, MUTED, LIGHT = STYLE_COLORS["ink"], STYLE_COLORS["muted"], STYLE_COLORS["light"]
LAND, COAST, RULE = "#EEF0F2", "#B7B7B7", "#D9DCE0"

PAL = PALETTE  # rose, blue, pale green, teal, violet, pink, gold, mauve
FLUXES = ["GNM", "GNR", "GNRa", "GNRh", "INH4", "INO3", "DNRA"]
FLUX_COL = {"GNM": PAL[6], "INH4": PAL[0], "GNR": PAL[1], "GNRa": PAL[3], "GNRh": PAL[4], "INO3": PAL[7], "DNRA": PAL[2]}
FLUX_LABEL = {"GNM": "Mineralization", "GNR": "Nitrification", "GNRa": "Autotrophic nitrif.", "GNRh": "Heterotrophic nitrif.",
              "INH4": "NH$_4^+$ immobilization", "INO3": "NO$_3^-$ immobilization", "DNRA": "DNRA"}
FLUX_TEX = {"GNM": "GNM", "GNR": "GNR", "GNRa": "GNR$_a$", "GNRh": "GNR$_h$", "INH4": "I$_{NH4}$", "INO3": "I$_{NO3}$", "DNRA": "DNRA"}
# information rungs and methods
ROLE = {"cov": PAL[1], "flux": PAL[3], "cal": PAL[6], "both": PAL[7], "bare": PAL[0], "random": PAL[6], "new": PAL[4],
        "between": PAL[0], "within": PAL[3], "measured": PAL[3], "completed": PAL[6], "zero": PAL[4]}
DIV_CMAP = LinearSegmentedColormap.from_list("pal_div", [PAL[1], "#FFFFFF", PAL[0]])   # blue - white - rose
SEQ_TEAL = LinearSegmentedColormap.from_list("pal_teal", ["#FFFFFF", PAL[3]])
SEQ_ROSE = LinearSegmentedColormap.from_list("pal_rose", ["#FFFFFF", PAL[0]])
SEQ_BLUE = LinearSegmentedColormap.from_list("pal_blue", ["#FFFFFF", PAL[1]])
SEQ_MAUVE = LinearSegmentedColormap.from_list("pal_mauve", ["#FFFFFF", PAL[7]])
SEQ_GOLD = LinearSegmentedColormap.from_list("pal_gold", ["#FFFFFF", PAL[6]])
BIV = [PAL[1], PAL[0], PAL[3], PAL[6]]  # (low u, low v) blue, (high u, low v) rose, (low u, high v) teal, (high, high) gold
FS = 13.0          # minimum and default type size (pt)
LETTER_FS = 20.0   # panel letters
TEXT_MM = 146.4    # width of a figure in the manuscript
MAIN_W = 12.1      # canvas width of all figures: 13 pt type is printed at 8 pt, 11.5 pt at 7 pt
MAIN_LETTER = 16.25
CELL_FS = 11.5       # dense heatmaps: 7 pt in print


# ----------------------------------------------------------------------------- style
def setup():
    configure_publication_style()
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "DejaVu Sans"]
    plt.rcParams.update({"axes.labelpad": 7, "xtick.major.pad": 5, "ytick.major.pad": 5, "legend.frameon": False,
                         "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
                         "legend.fontsize": FS, "axes.labelweight": "normal", "mathtext.default": "regular"})


def publication_figure(figsize):
    """Compact canvas (x0.78) so that 13 pt type reads as ~7 pt at 180 mm width."""
    return plt.figure(figsize=np.asarray(figsize) * 0.78)


def ax_style(ax, xlabel=None, ylabel=None, n=5, x=True, y=True):
    """style_axis + regular weight + a sensible number of ticks."""
    style_axis(ax, xlabel, ylabel, tick_size=FS, label_size=FS)
    if n:
        numeric_ticks(ax, x=x, y=y, n=n)
        style_axis(ax, tick_size=FS, label_size=FS)
    for t in ax.get_xticklabels() + ax.get_yticklabels() + [ax.xaxis.label, ax.yaxis.label]:
        t.set_fontweight("normal")


def txt(ax, x, y, s, **kw):
    kw.setdefault("fontsize", FS); kw.setdefault("color", INK); kw.setdefault("fontweight", "normal")
    return ax.text(x, y, s, **kw)


def outside_legend(ax, above=False, pad_pt=55, right=False, **kwargs):
    from matplotlib.transforms import ScaledTranslation
    offset = (pad_pt if above else -pad_pt) / 72
    transform = ax.transAxes + ScaledTranslation(0, offset, ax.figure.dpi_scale_trans)
    kwargs.setdefault("fontsize", FS)
    return ax.legend(loc=("lower " if above else "upper ") + ("right" if right else "center"), bbox_to_anchor=(1 if right else .5, 1 if above else 0),
                     bbox_transform=transform, borderaxespad=0, **kwargs)


def shared_legend(fig, ax, gap_pt=5, **kwargs):
    """One legend for a row of panels, centred below the grid; it does not take space from any single panel."""
    from matplotlib.transforms import ScaledTranslation
    h, l = ax.get_legend_handles_labels(); kwargs.setdefault("fontsize", FS)
    bottom = min(r["target"].y0 for r in fig._panel_records)
    return fig.legend(h, l, loc="upper center", bbox_to_anchor=(.5, bottom), borderaxespad=0, frameon=False,
                      bbox_transform=fig.transFigure + ScaledTranslation(0, -gap_pt / 72, fig.dpi_scale_trans), **kwargs)


# ----------------------------------------------------------------------------- layout
def draw_panel(fig, ss, key, draw):
    """Register the complete panel, including colourbars and outside legends."""
    before = set(fig.axes)
    draw(fig, ss)
    axes = [ax for ax in fig.axes if ax not in before]
    if not hasattr(fig, "_panel_records"):
        fig._panel_records = []
    fig._panel_records.append(dict(key=key, axes=axes, target=ss.get_position(fig).frozen()))


def _panel_bbox(fig, axes, renderer):
    boxes = [ax.get_tightbbox(renderer) for ax in axes if ax.get_visible()]
    return Bbox.union([b for b in boxes if b is not None]).transformed(fig.transFigure.inverted())


def refine_layout(fig):
    """Fit the outer visual bounds of every panel into its grid cell (type stays in points)."""
    fig.canvas.draw()
    for t in fig.findobj(Text):
        if t.get_text():
            t.set_fontsize(CELL_FS if t.get_gid() == "dense" else max(FS, t.get_fontsize()))
            t.set_fontweight("normal")
            if t.get_color() in ("black", "k", "#000000"):
                t.set_color(INK)
    records = getattr(fig, "_panel_records", [])
    for rec in records:
        for ax in rec["axes"]:
            ax.set_axes_locator(None)
    # maps keep their aspect: derive the row height from the map, then share it with row neighbours
    for rec in records:
        fixed = [ax for ax in rec["axes"] if ax.get_gid() in ("physical_basemap", "fixed_aspect")]
        if len(rec["axes"]) != 1 or not fixed:
            continue
        ax = rec["axes"][0]; allocated = rec["target"]
        for _ in range(6):
            fig.canvas.draw(); outer = _panel_bbox(fig, rec["axes"], fig.canvas.get_renderer())
            sx = allocated.width / outer.width; p = ax.get_position(original=True)
            ax.set_position([allocated.x0 + (p.x0 - outer.x0) * sx, p.y0, p.width * sx, p.height * sx], which="both")
        fig.canvas.draw(); outer = _panel_bbox(fig, rec["axes"], fig.canvas.get_renderer())
        desired = Bbox.from_extents(allocated.x0, allocated.y1 - outer.height, allocated.x1, allocated.y1)
        for other in records:
            prev = other["target"]
            if abs(prev.y0 - allocated.y0) < 1e-8 and abs(prev.y1 - allocated.y1) < 1e-8:
                other["target"] = Bbox.from_extents(prev.x0, desired.y0, prev.x1, desired.y1)
    report = []
    for rec in records:
        target, axes = rec["target"], rec["axes"]
        for _ in range(18):
            fig.canvas.draw()
            outer = _panel_bbox(fig, axes, fig.canvas.get_renderer())
            err = np.array(outer.extents) - np.array(target.extents)
            if np.max(np.abs(err * np.tile(fig.get_size_inches(), 2) * 72)) < 0.35:
                break
            sx, sy = target.width / outer.width, target.height / outer.height
            for ax in axes:
                p = ax.get_position(original=True)
                ax.set_position([target.x0 + (p.x0 - outer.x0) * sx, target.y0 + (p.y0 - outer.y0) * sy, p.width * sx, p.height * sy], which="both")
        fig.canvas.draw()
        outer = _panel_bbox(fig, axes, fig.canvas.get_renderer())
        resid = (np.array(outer.extents) - target.extents) * np.tile(fig.get_size_inches(), 2) * 72
        report.append(dict(panel=rec["key"], outer=list(outer.extents), max_residual_pt=float(np.max(np.abs(resid)))))
    return report


def add_panel_letters(fig, report, size=LETTER_FS):
    W, H = fig.get_size_inches() * 72
    for p in report:
        x0, y0, x1, y1 = p["outer"]
        fig.text(x0 - 5 / W, y1 + 2 / H, p["panel"], ha="right", va="top", fontsize=size, fontweight="normal",
                 fontfamily="Arial", color=INK, clip_on=False, zorder=100)


def audit_style(fig):
    """Colours must be palette entries or neutrals (numeric colour maps and the bivariate key excepted)."""
    approved = [to_rgb(c) for c in PAL]
    neutral = [to_rgb(c) for c in [INK, MUTED, LIGHT, "white", "black", LAND, COAST, RULE]]
    bad = []
    from matplotlib.artist import Artist
    for art in fig.findobj(Artist):
        if not art.get_visible() or isinstance(art, Text) or art.get_gid() in ("palette_bivariate", "numeric_map"):
            continue
        if hasattr(art, "get_array") and art.get_array() is not None:
            continue
        getters = ["get_color", "get_facecolor", "get_edgecolor"]
        if isinstance(art, Line2D):
            if art.get_linestyle() in [None, "None", "", "none"]:
                getters.remove("get_color")
            if art.get_marker() not in [None, "None", "", "none"]:
                getters += ["get_markerfacecolor", "get_markeredgecolor"]
        for getter in getters:
            if not hasattr(art, getter):
                continue
            try:
                cols = to_rgba_array(getattr(art, getter)())
            except (TypeError, ValueError):
                continue
            for rgba in cols:
                if rgba[3] == 0:
                    continue
                if not any(np.allclose(rgba[:3], c, atol=2e-3) for c in approved + neutral):
                    bad.append(dict(artist=type(art).__name__, getter=getter, rgb=[round(float(v), 3) for v in rgba[:3]]))
    fonts = [t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text()]
    uniq = {tuple(b["rgb"]): b for b in bad}
    return dict(palette="nature_new", unexpected_colours=list(uniq.values()), n_unexpected=len(bad),
                minimum_visible_font_pt=min(fonts) if fonts else None, canvas_size_inches=fig.get_size_inches().tolist())


def scale_pdf(path, mm=TEXT_MM):
    """Scale the page to its printed width, so that type sizes in the file are the printed ones."""
    from pypdf import PdfReader, PdfWriter
    w = PdfWriter(clone_from=path); page = w.pages[0]
    page.scale_by(mm / 25.4 * 72 / float(page.mediabox.width)); w.write(path)


def save(fig, stem, letters=True, preview=False, main=False):
    """Align panels, add letters, audit colours, export PNG (600 dpi) and PDF. `main`: printed at text width with 8 pt type."""
    folder = FIGDIR
    os.makedirs(folder, exist_ok=True); os.makedirs(QA, exist_ok=True)
    report = refine_layout(fig)
    if letters and len(report) > 1:
        add_panel_letters(fig, report, MAIN_LETTER if main else LETTER_FS)
    style = audit_style(fig)
    style["alignment"] = report
    if main:
        b = fig.get_tightbbox(fig.canvas.get_renderer()).padded(.06); k = TEXT_MM / 25.4 / b.width
        print(f"{stem}: printed type {FS * k:.2f} pt, height {b.height * k * 25.4:.0f} mm")
    with open(os.path.join(QA, stem + "_style.json"), "w", encoding="utf-8") as f:
        json.dump(style, f, indent=1)
    if style["unexpected_colours"]:
        print(f"[palette] {stem}: {len(style['unexpected_colours'])} colour(s) outside nature_new:", [b["rgb"] for b in style["unexpected_colours"]][:6])
    if preview or os.environ.get("FIG_PREVIEW") == "1":
        fig.savefig(os.path.join(QA, stem + "_preview.png"), dpi=110, bbox_inches="tight", pad_inches=0.06, facecolor="white")
        plt.close(fig)
        return
    fig.savefig(os.path.join(folder, stem + ".svg"), bbox_inches="tight", pad_inches=0.06, facecolor="white") if os.environ.get("FIG_SVG") else None
    fig.savefig(os.path.join(folder, stem + ".png"), dpi=600, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    fig.savefig(os.path.join(folder, stem + ".pdf"), bbox_inches="tight", pad_inches=0.06, facecolor="white", metadata={"Title": stem})
    if main:
        scale_pdf(os.path.join(folder, stem + ".pdf"))
    fig.savefig(os.path.join(QA, stem + "_preview.png"), dpi=110, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- colour helpers
def bivariate(u, v):
    c = [np.array(to_rgb(x)) for x in BIV]
    u = np.clip(np.asarray(u, float), 0, 1)[:, None]; v = np.clip(np.asarray(v, float), 0, 1)[:, None]
    return (1 - u) * (1 - v) * c[0] + u * (1 - v) * c[1] + (1 - u) * v * c[2] + u * v * c[3]


def rank01(x, ref=None):
    x = np.asarray(x, float)
    ref = np.sort((x if ref is None else np.asarray(ref, float))[~np.isnan(x if ref is None else np.asarray(ref, float))])
    out = np.full(len(x), np.nan); ok = ~np.isnan(x)
    out[ok] = np.searchsorted(ref, x[ok], side="right") / len(ref)
    return out


def bivariate_key(ax, rect, xlabel, ylabel):
    key = ax.inset_axes(rect)
    u, v = np.meshgrid(np.linspace(0, 1, 40), np.linspace(0, 1, 40))
    key.imshow(bivariate(u.ravel(), v.ravel()).reshape(40, 40, 3), origin="lower", extent=[0, 1, 0, 1]).set_gid("palette_bivariate")
    key.set_xticks([0, 1]); key.set_yticks([0, 1])
    key.set_xlabel(xlabel, fontsize=FS, labelpad=3); key.set_ylabel(ylabel, fontsize=FS, labelpad=3)
    key.tick_params(length=3, pad=3, labelsize=FS)
    for s in key.spines.values():
        s.set_color(INK); s.set_linewidth(0.9)
    return key


def hcolorbar(fig, cax, mappable, label, ticks=None):
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    cb.set_label(label, fontsize=FS)
    if ticks is not None:
        cb.set_ticks(ticks)
    cb.ax.tick_params(labelsize=FS, length=4, width=1.0)
    cb.outline.set_linewidth(1.0); cb.outline.set_edgecolor(INK)
    return cb


def line_colorbar(fig, ax, im, label, lo, hi, y=-.3, x=.80, w=.16, h=.06):
    """Colour bar on one text line below an axis: label, lower limit, bar, upper limit."""
    cax = ax.inset_axes([x, y - h / 2, w, h]); cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.set_ticks([]); cb.minorticks_off(); cax.tick_params(length=0)
    cb.outline.set_linewidth(1.0); cb.outline.set_edgecolor(INK)
    for xx, t, a in ((-.04, f"{label}   {lo}", "right"), (1.04, hi, "left")):
        txt(cax, xx, .5, t, transform=cax.transAxes, ha=a, va="center")


def cell_text(v, fmt="{:.2f}"):
    """Formatted number with a true minus sign and no signed zero ('-0.00', '+0.00' -> '0.00')."""
    s = fmt.format(v)
    if float(s.replace("+", "")) == 0:
        s = fmt.replace("+", "").format(0.0)
    return s.replace("-", "−")


def annot_heatmap(ax, M, cmap, vmin, vmax, fmt="{:.2f}", rows=None, cols=None, na="", dense=False):
    """Heatmap with the value written in every cell (numeric colour map). `dense`: cells and column names at 7 pt in print."""
    M = np.asarray(M, float)
    cm = cmap.copy(); cm.set_bad("white")
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cm, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
    im.set_gid("numeric_map")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, cell_text(M[i, j], fmt) if np.isfinite(M[i, j]) else na, ha="center", va="center", fontsize=FS, color=INK, gid="dense" if dense else None)
    ax.set_xticks(range(M.shape[1])); ax.set_yticks(range(M.shape[0]))
    if cols is not None:
        ax.set_xticklabels(cols)
    if rows is not None:
        ax.set_yticklabels(rows)
    ax.tick_params(length=4, width=1.0, labelsize=FS)
    if dense:
        for t in ax.get_xticklabels():
            t.set_gid("dense")
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def trim_xaxis(ax, hi, lo=None):
    """End the bottom axis line at `hi` so right-hand value columns do not sit on a numeric scale."""
    ax.spines["bottom"].set_bounds(ax.get_xlim()[0] if lo is None else lo, hi)


def band_line(ax, x, y, lo=None, hi=None, color=PAL[1], label=None, marker="o", ls="-", lw=2.6, ms=7):
    if lo is not None:
        ax.fill_between(x, lo, hi, color=color, alpha=0.35, lw=0)
    return ax.plot(x, y, color=color, lw=lw, ls=ls, marker=marker, ms=ms, mfc=color, mec=INK, mew=0.9, label=label)[0]


def dumbbell(ax, ypos, a, b, ca, cb, fmt="{:.2f}", ma="o", mb="D", label_a=None, label_b=None, s=95, annotate=True, dy=0.28):
    """Two values per row joined by a neutral rule, with direct value labels."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    for y, u, v in zip(ypos, a, b):
        ax.hlines(y, min(u, v), max(u, v), color=COAST, lw=2.0, zorder=1)
    ax.scatter(a, ypos, s=s, color=ca, edgecolors=INK, linewidths=0.9, marker=ma, zorder=3, label=label_a)
    ax.scatter(b, ypos, s=s, color=cb, edgecolors=INK, linewidths=0.9, marker=mb, zorder=3, label=label_b)
    if annotate:
        for y, u, v in zip(ypos, a, b):
            ax.text(u, y + dy, fmt.format(u), ha="center", va="bottom", fontsize=FS, color=INK)
            ax.text(v, y - dy, fmt.format(v), ha="center", va="top", fontsize=FS, color=INK)


def hexpanel(fig, ss, x, y, cmap, xlabel, ylabel, note=None, lim=None, gridsize=34, cbar_label="Records per hexagon", vmax=None):
    """Observed-vs-predicted hexagonal density with a horizontal colour bar underneath."""
    g = ss.subgridspec(2, 1, height_ratios=[1, 0.055], hspace=0.62)
    ax = fig.add_subplot(g[0])
    lim = lim or (float(np.nanmin([x.min(), y.min()])), float(np.nanmax([x.max(), y.max()])))
    hb = ax.hexbin(x, y, gridsize=gridsize, extent=(lim[0], lim[1], lim[0], lim[1]), cmap=cmap, mincnt=1, bins="log", linewidths=0.0, vmax=vmax)
    hb.set_gid("numeric_map")
    ax.plot(lim, lim, color=INK, lw=1.2, ls="--", zorder=5)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal", adjustable="box")
    ax_style(ax, xlabel, ylabel, n=4)
    if note:
        ax.text(0.04, 0.96, note, transform=ax.transAxes, ha="left", va="top", fontsize=FS, color=INK)
    cax = fig.add_subplot(g[1])
    cb = hcolorbar(fig, cax, hb, cbar_label)
    return ax, cb


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


# ----------------------------------------------------------------------------- maps
MAP_CRS = "+proj=robin +lon_0=0 +datum=WGS84 +units=m +no_defs"
_tf_map = None
_land = None


def map_proj(lon, lat):
    global _tf_map
    if _tf_map is None:
        from pyproj import Transformer
        _tf_map = Transformer.from_crs("EPSG:4326", MAP_CRS, always_xy=True)
    return _tf_map.transform(np.asarray(lon, float), np.asarray(lat, float))


def land():
    global _land
    if _land is None:
        import geopandas as gpd
        from shapely.geometry import box
        g = gpd.read_file(os.path.join(BASEMAP, "ne_50m_land.geojson"))
        g = g[g.geometry.bounds["miny"] > -60]
        geometry = g.geometry.union_all().intersection(box(-180, -58, 180, 84))
        _land = gpd.GeoSeries([geometry], crs="EPSG:4326").to_crs(MAP_CRS)
    return _land


def basemap(ax, extent=None):
    """Coast-only Robinson map; `extent` = (lon0, lon1, lat0, lat1) for regional insets."""
    ax.set_gid("physical_basemap")
    land().plot(ax=ax, color=LAND, edgecolor=COAST, linewidth=0.45, zorder=0)
    if extent is not None:
        xs, ys = map_proj([extent[0], extent[1], extent[0], extent[1]], [extent[2], extent[2], extent[3], extent[3]])
        ax.set_xlim(min(xs), max(xs)); ax.set_ylim(min(ys), max(ys))
    else:
        xs, _ = map_proj([-180, 180], [0, 0]); ax.set_xlim(xs[0], xs[1])
        _, y0 = map_proj(0, -58); _, y1 = map_proj(0, 84); ax.set_ylim(y0, y1)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_aspect("equal")


INSETS = [("Eastern North America", (-98, -66, 26, 49)), ("Europe", (-10, 32, 36, 60)), ("East Asia", (100, 145, 18, 44))]


def map_with_insets(fig, ss, plot_points, insets=INSETS, width_ratios=(4.3, 1), inset_aspect=1.8):
    """World map on the left, three aligned regional zooms stacked on the right.
    `plot_points(ax, scale)` draws the data on whichever axes it receives. Returns the main axes."""
    g = ss.subgridspec(1, 2, width_ratios=list(width_ratios), wspace=.09)
    ax = fig.add_subplot(g[0]); basemap(ax); plot_points(ax, 1.0)
    zoom = g[1].subgridspec(len(insets), 1, hspace=.23)
    for k, (name, extent) in enumerate(insets):
        z = fig.add_subplot(zoom[k]); basemap(z, extent=extent)
        x0, x1 = z.get_xlim(); y0, y1 = z.get_ylim(); xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
        width = max(x1 - x0, (y1 - y0) * inset_aspect); height = width / inset_aspect
        z.set_xlim(xm - width / 2, xm + width / 2); z.set_ylim(ym - height / 2, ym + height / 2)
        plot_points(z, 1.35)
        for sp in z.spines.values():
            sp.set_visible(True); sp.set_color(MUTED); sp.set_linewidth(.9)
        z.text(0, 1.015, name, transform=z.transAxes, ha="left", va="bottom", fontsize=FS, color=INK)
        xx = [xm - width / 2, xm + width / 2, xm + width / 2, xm - width / 2, xm - width / 2]
        yy = [ym - height / 2, ym - height / 2, ym + height / 2, ym + height / 2, ym - height / 2]
        ax.plot(xx, yy, color=MUTED, lw=.9, zorder=5)
    return ax


# ----------------------------------------------------------------------------- vector schematics
# Flat vector icons used where the reference project used generated illustrations.
# If an illustration bitmap `figures/_assets/<name>.png` exists, `strip()` uses it instead.
def _box(ax, x, y, w, h, fc, ec=INK, lw=1.2, r=0.06, z=3):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    ax.add_patch(p); return p


def _arrow(ax, p0, p1, color=INK, lw=1.6, ms=14, ls="-", z=4, rad=0.0):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, linestyle=ls, zorder=z,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0)
    ax.add_patch(a); return a


# ----------------------------------------------------------------------------- data
def load_base():
    """Corrected records, log10 rates (NaN = not measured or zero) and the mask of reported zeros."""
    from common import build, targets
    df, X, _ = build()
    return df, X, targets(df), (df[FLUXES].values.astype(float) == 0)


def res(name):
    return os.path.join(RES, name)
