# -*- coding: utf-8 -*-
"""Vector illustration kit (isometric style) for the schematic panels.

Every element is drawn with matplotlib patches in the `nature_new` palette, INK
outlines and neutral greys; side faces are shaded by transparency only (no new
hues). Icons take a centre (cx, cy) and a scale s in data units of an axes with
equal aspect. No icon writes text, so all labels stay native and >= 13 pt.
"""
import os

import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path
from matplotlib.patches import PathPatch

from figkit import (BASEMAP, COAST, DIV_CMAP, FLUX_COL, INK, LIGHT, MUTED, PAL, RULE,
                    _arrow)

C30, S30 = np.cos(np.pi / 6), 0.5


# --------------------------------------------------------------------- primitives
def _rgba(c, a=1.0):
    return to_rgba(c, a)


def _poly(ax, pts, fc, a=1.0, ec=INK, lw=1.0, z=3, gid=None):
    p = Polygon(pts, closed=True, facecolor=_rgba(fc, a) if fc != "none" else "none", edgecolor=ec, linewidth=lw, zorder=z, joinstyle="round")
    if gid:
        p.set_gid(gid)
    ax.add_patch(p)
    return p


def iso_proj(ox, oy, k):
    """Isometric projection: x to the upper right, y to the upper left, z up."""
    return lambda x, y, z=0.0: (ox + (x - y) * C30 * k, oy + (x + y) * S30 * k + z * k)


def card(ax, x, y, w, h, fc, r=0.08, shadow=0.045, lw=1.2, z=3):
    """Rounded box with a soft offset shadow (neutral grey)."""
    if shadow:
        ax.add_patch(FancyBboxPatch((x + shadow, y - shadow), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    facecolor=RULE, edgecolor="none", zorder=z - 0.2))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", facecolor=fc, edgecolor=INK, linewidth=lw, zorder=z))


# --------------------------------------------------------------------- soil monolith
def soil_monolith(ax, cx, cy, s=1.0, seed=2, z=3):
    """Isometric soil block: grass on top, O / A / B horizons, roots and stones."""
    rng = np.random.RandomState(seed)
    a = b = 0.62
    layers = [(0.27, PAL[4]), (0.23, PAL[0]), (0.10, PAL[6])]          # bottom -> top: B, A, O
    H = sum(t for t, _ in layers)
    P = iso_proj(cx, cy - ((a + b) * S30 + H) / 2 * s, s)
    z0 = 0.0
    for t, col in layers:
        z1 = z0 + t
        _poly(ax, [P(0, 0, z0), P(0, b, z0), P(0, b, z1), P(0, 0, z1)], col, 1.0, lw=0.9, z=z)          # left face
        _poly(ax, [P(0, 0, z0), P(a, 0, z0), P(a, 0, z1), P(0, 0, z1)], col, 0.62, lw=0.9, z=z)         # right face (shaded)
        z0 = z1
    _poly(ax, [P(0, 0, H), P(a, 0, H), P(a, b, H), P(0, b, H)], PAL[2], 1.0, lw=1.0, z=z)                # grass surface
    # stones in the B horizon
    for _ in range(5):
        u, w = rng.uniform(0.08, 0.54), rng.uniform(0.05, 0.22)
        face = rng.rand() > 0.5
        cxy = P(0, u, w) if face else P(u, 0, w)
        ax.add_patch(Ellipse(cxy, 0.06 * s, 0.035 * s, facecolor="white", edgecolor=MUTED, linewidth=0.7, zorder=z + 0.2))
    # roots in the A and O horizons (left face)
    for u in (0.14, 0.33, 0.50):
        zs = np.linspace(H, H - rng.uniform(0.20, 0.32), 8)
        us = u + 0.025 * np.sin(np.linspace(0, 3, 8) + rng.rand() * 3)
        pts = [P(0, uu, zz) for uu, zz in zip(us, zs)]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=INK, lw=0.9, zorder=z + 0.3, solid_capstyle="round")
    # outer silhouette
    sil = [P(0, 0, 0), P(a, 0, 0), P(a, 0, H), P(a, b, H), P(0, b, H), P(0, b, 0)]
    _poly(ax, sil, "none", lw=1.4, z=z + 0.4)
    # grass tufts
    for _ in range(9):
        u, w = rng.uniform(0.08, 0.56, 2)
        bx, by = P(u, w, H)
        for ang in (-0.45, 0.0, 0.42):
            ax.plot([bx, bx + 0.045 * s * np.sin(ang)], [by, by + 0.07 * s * np.cos(ang)], color=PAL[3], lw=1.7, zorder=z + 0.5, solid_capstyle="round")


# --------------------------------------------------------------------- vials, pipette, rack
def vial(ax, x, y, w, h, col=None, frac=0.55, z=3, cap=True):
    """Test tube with rounded bottom, liquid surface and glass highlight; (x, y) = bottom-left."""
    r = w / 2
    t = np.linspace(np.pi, 2 * np.pi, 24)
    outline = [(x, y + h)] + [(x + r + r * np.cos(tt), y + r + r * np.sin(tt)) for tt in t] + [(x + w, y + h)]
    body = Polygon(outline + [(x + w, y + h), (x, y + h)], closed=True, facecolor="white", edgecolor="none", zorder=z)
    ax.add_patch(body)
    if col is not None and frac > 0:
        top = y + frac * h
        liq = [(x, top)] + [(x + r + r * np.cos(tt), y + r + r * np.sin(tt)) for tt in t] + [(x + w, top)]
        _poly(ax, liq, col, 1.0, ec="none", lw=0, z=z + 0.1)
        ax.add_patch(Ellipse((x + r, top), w, 0.22 * w, facecolor=_rgba(col, 0.55), edgecolor=INK, linewidth=0.6, zorder=z + 0.2))
        ax.plot([x + 0.22 * w, x + 0.22 * w], [y + 0.32 * w, top - 0.06 * w], color="white", lw=1.6, alpha=0.9, zorder=z + 0.25, solid_capstyle="round")
    ax.add_patch(PathPatch(Path(outline), facecolor="none", edgecolor=INK, linewidth=1.25, zorder=z + 0.3))
    ax.add_patch(Ellipse((x + r, y + h), w, 0.22 * w, facecolor="white", edgecolor=INK, linewidth=1.0, zorder=z + 0.3))
    if cap:
        ax.add_patch(FancyBboxPatch((x - 0.08 * w, y + h + 0.02 * w), 1.16 * w, 0.30 * w, boxstyle=f"round,pad=0,rounding_size={0.06 * w}",
                                    facecolor=RULE, edgecolor=INK, linewidth=1.0, zorder=z + 0.4))


def pipette(ax, tip, s=1.0, angle=28, drop=PAL[1], z=6):
    """Pipette whose tip is at `tip`, tilted by `angle` degrees, releasing one drop."""
    a = np.radians(angle)
    u = np.array([np.sin(a), np.cos(a)])            # along the pipette, from tip upwards
    n = np.array([np.cos(a), -np.sin(a)])
    tx, ty = tip
    L, w0, w1 = 0.42 * s, 0.012 * s, 0.035 * s
    p0 = np.array([tx, ty])
    pts = [p0 + n * w0, p0 + u * 0.12 * s + n * w1, p0 + u * L + n * w1, p0 + u * L - n * w1, p0 + u * 0.12 * s - n * w1, p0 - n * w0]
    _poly(ax, [tuple(p) for p in pts], "white", lw=1.1, z=z)
    lq = [p0 + n * w0 * 0.6, p0 + u * 0.10 * s + n * w1 * 0.7, p0 + u * 0.10 * s - n * w1 * 0.7, p0 - n * w0 * 0.6]
    _poly(ax, [tuple(p) for p in lq], drop, 1.0, ec="none", lw=0, z=z + 0.1)
    top = p0 + u * L
    ax.add_patch(FancyBboxPatch((top[0] - 0.05 * s, top[1] - 0.005 * s), 0.10 * s, 0.10 * s, boxstyle=f"round,pad=0,rounding_size={0.03 * s}",
                                facecolor=RULE, edgecolor=INK, linewidth=1.0, zorder=z + 0.2))
    ax.add_patch(Circle((top[0], top[1] + 0.13 * s), 0.05 * s, facecolor=PAL[7], edgecolor=INK, linewidth=1.0, zorder=z + 0.2))
    d = np.array([tx, ty - 0.075 * s]); rr = 0.022 * s
    tear = [(d[0] + rr * np.cos(t), d[1] + rr * np.sin(t)) for t in np.linspace(-np.pi * 0.15, np.pi * 1.15, 20)] + [(d[0], d[1] + 2.4 * rr)]
    _poly(ax, tear, drop, 1.0, lw=0.8, z=z + 0.1)


def vial_rack(ax, cx, cy, s=1.0, n=5, filled=(1, 3), col=PAL[7], empty_col=None):
    """Rack of n tubes; `filled` tubes carry the measured target flux (anchor samples)."""
    w, h, gap = 0.13 * s, 0.52 * s, 0.07 * s
    W = n * w + (n - 1) * gap
    x0, y0 = cx - W / 2, cy - h / 2
    for k in range(n):
        vial(ax, x0 + k * (w + gap), y0, w, h, col if k in filled else empty_col, 0.55 if k in filled else (0.30 if empty_col else 0), z=3)
    # front bar and feet of the rack
    card(ax, x0 - 0.06 * s, y0 + 0.30 * h, W + 0.12 * s, 0.11 * h, LIGHT, r=0.015 * s, shadow=0, lw=1.1, z=4)
    card(ax, x0 - 0.06 * s, y0 - 0.06 * h, W + 0.12 * s, 0.07 * h, LIGHT, r=0.015 * s, shadow=0, lw=1.1, z=4)
    for xx in (x0 - 0.04 * s, x0 + W + 0.02 * s):
        ax.add_patch(Rectangle((xx, y0 - 0.06 * h), 0.02 * s, 0.47 * h, facecolor=LIGHT, edgecolor=INK, linewidth=1.0, zorder=4))


# --------------------------------------------------------------------- globe with real coastlines
_GLOBE = {}
_R = 6371000.0


def _visible_ortho(geoms, lon0, lat0):
    """Clip lon/lat polygons to the visible hemisphere and project them orthographically."""
    import geopandas as gpd
    import shapely
    from shapely import make_valid
    from shapely.geometry import Point
    from shapely.ops import unary_union
    aeqd = f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +R={_R} +units=m +no_defs"
    ortho = f"+proj=ortho +lat_0={lat0} +lon_0={lon0} +R={_R} +units=m +no_defs"
    finite = lambda g: g is not None and not g.is_empty and np.isfinite(shapely.get_coordinates(g)).all()
    disk = Point(0, 0).buffer(0.985 * np.pi / 2 * _R, 128)
    # remove the (invisible) neighbourhood of the antipode, where the azimuthal projection folds
    from shapely.geometry import box as _box
    alon, alat = ((lon0 + 360) % 360) - 180, -lat0
    cut = [_box(max(alon - 30, -180), max(alat - 30, -90), min(alon + 30, 180), min(alat + 30, 90))]
    if alon - 30 < -180:
        cut.append(_box(alon - 30 + 360, max(alat - 30, -90), 180, min(alat + 30, 90)))
    if alon + 30 > 180:
        cut.append(_box(-180, max(alat - 30, -90), alon + 30 - 360, min(alat + 30, 90)))
    cleaned = []
    for g in geoms:
        g = make_valid(g)
        for c in cut:
            g = g.difference(c)
        if not g.is_empty:
            cleaned.append(g)
    src = gpd.GeoSeries(cleaned, crs="EPSG:4326").explode(index_parts=False)
    parts = []
    for g in src.to_crs(aeqd).geometry:
        if not finite(g):
            continue
        try:
            v = make_valid(g).intersection(disk)
        except Exception:
            continue
        if finite(v):
            parts.append(v)
    if not parts:
        return None, ortho
    vis = gpd.GeoSeries(parts, crs=aeqd).to_crs(ortho)
    return unary_union([make_valid(g) for g in vis if finite(g)]), ortho


def _land_lonlat():
    import geopandas as gpd
    if "land" not in _GLOBE:
        _GLOBE["land"] = list(gpd.read_file(os.path.join(BASEMAP, "ne_50m_land.geojson")).geometry)
    return _GLOBE["land"]


def _globe_geom(lon0, lat0):
    key = (lon0, lat0)
    if key not in _GLOBE:
        g, ortho = _visible_ortho(_land_lonlat(), lon0, lat0)
        _GLOBE[key] = (g, _R, ortho)
    return _GLOBE[key]


def _iter_polys(geom):
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    if hasattr(geom, "geoms"):
        out = []
        for g in geom.geoms:
            out += _iter_polys(g)
        return out
    return []


def globe(ax, cx, cy, r, lon0=20, lat0=22, highlight=None, sites=None, z=3, land_col=None):
    """Orthographic globe; `highlight` = (lon0, lon1, lat0, lat1) box filled in rose; `sites` = (lons, lats)."""
    from pyproj import Transformer
    from shapely.geometry import box
    geom, R, ortho = _globe_geom(lon0, lat0)
    sc = r / R
    land_col = land_col or PAL[2]
    ax.add_patch(Circle((cx, cy), r, facecolor=_rgba(PAL[1], 0.32), edgecolor="none", zorder=z))
    tf = Transformer.from_crs("EPSG:4326", ortho, always_xy=True)
    lat_r, lon_r = np.radians(lat0), np.radians(lon0)

    def visible(lon, lat):
        la, lo = np.radians(lat), np.radians(lon)
        return np.sin(lat_r) * np.sin(la) + np.cos(lat_r) * np.cos(la) * np.cos(lo - lon_r) > 0.02

    def line(lons, lats):
        m = visible(lons, lats)
        X, Y = tf.transform(np.where(m, lons, np.nan), np.where(m, lats, np.nan))
        ax.plot(cx + np.asarray(X) * sc, cy + np.asarray(Y) * sc, color=_rgba(INK, 0.22), lw=0.6, zorder=z + 0.1)
    for lo in range(-180, 180, 30):
        line(np.full(90, float(lo)), np.linspace(-89, 89, 90))
    for la in range(-60, 90, 30):
        line(np.linspace(-180, 180, 180), np.full(180, float(la)))
    hl = None
    if highlight is not None:
        from shapely import make_valid
        hb = box(highlight[0], highlight[2], highlight[1], highlight[3])
        clip = [make_valid(g).intersection(hb) for g in _land_lonlat()]
        hl, _ = _visible_ortho([g for g in clip if not g.is_empty], lon0, lat0)
    for g, col in ((geom, land_col), (hl, PAL[0])):
        if g is None:
            continue
        for p in _iter_polys(g):
            xs, ys = np.asarray(p.exterior.xy)
            if not np.all(np.isfinite(xs)):
                continue
            _poly(ax, list(zip(cx + xs * sc, cy + ys * sc)), col, 1.0, ec=MUTED, lw=0.45, z=z + 0.2)
    if sites is not None:
        lons, lats = np.asarray(sites[0], float), np.asarray(sites[1], float)
        m = visible(lons, lats)
        X, Y = tf.transform(lons[m], lats[m])
        ax.scatter(cx + np.asarray(X) * sc, cy + np.asarray(Y) * sc, s=7, color=PAL[0], edgecolors=INK, linewidths=0.4, zorder=z + 0.4)
    ax.add_patch(Circle((cx, cy), r, facecolor="none", edgecolor=INK, linewidth=1.3, zorder=z + 0.5))
    # specular highlight
    t = np.linspace(np.radians(110), np.radians(160), 20)
    ax.plot(cx + 0.80 * r * np.cos(t), cy + 0.80 * r * np.sin(t), color="white", lw=2.2, alpha=0.9, zorder=z + 0.45, solid_capstyle="round")


# --------------------------------------------------------------------- vegetation
def tree(ax, x, y, s=1.0, z=3):
    """Broadleaf tree standing on (x, y)."""
    ax.add_patch(Rectangle((x - 0.022 * s, y), 0.044 * s, 0.20 * s, facecolor=MUTED, edgecolor=INK, linewidth=0.8, zorder=z))
    for (dx, dy, rr, col) in ((-0.075, 0.25, 0.085, PAL[3]), (0.075, 0.25, 0.085, PAL[3]), (0.0, 0.34, 0.11, PAL[3]), (-0.03, 0.30, 0.05, PAL[2])):
        ax.add_patch(Circle((x + dx * s, y + dy * s), rr * s, facecolor=col, edgecolor=INK if col == PAL[3] else "none", linewidth=0.8, zorder=z + 0.1))


def conifer(ax, x, y, s=1.0, z=3):
    ax.add_patch(Rectangle((x - 0.018 * s, y), 0.036 * s, 0.10 * s, facecolor=MUTED, edgecolor=INK, linewidth=0.8, zorder=z))
    for k, (w, yy) in enumerate(((0.13, 0.08), (0.105, 0.18), (0.08, 0.27))):
        _poly(ax, [(x - w * s, y + yy * s), (x + w * s, y + yy * s), (x, y + (yy + 0.16) * s)], PAL[3], 1.0, lw=0.8, z=z + 0.1 + 0.01 * k)


def grass(ax, x, y, s=1.0, z=3, n=7, seed=0):
    rng = np.random.RandomState(seed)
    for k in range(n):
        bx = x + (k - (n - 1) / 2) * 0.03 * s
        h = (0.14 + 0.10 * rng.rand()) * s
        lean = (rng.rand() - 0.5) * 0.10 * s
        _poly(ax, [(bx - 0.014 * s, y), (bx + 0.014 * s, y), (bx + lean, y + h)], PAL[3] if k % 2 else PAL[2], 1.0, ec=MUTED, lw=0.5, z=z + 0.01 * k)


def crop(ax, x, y, s=1.0, z=3, n=3):
    for k in range(n):
        bx = x + (k - (n - 1) / 2) * 0.075 * s
        top = y + 0.30 * s
        ax.plot([bx, bx], [y, top], color=INK, lw=1.0, zorder=z)
        ax.add_patch(Ellipse((bx + 0.03 * s, y + 0.12 * s), 0.07 * s, 0.022 * s, angle=35, facecolor=PAL[2], edgecolor=INK, linewidth=0.6, zorder=z + 0.1))
        for j in range(5):
            for side in (-1, 1):
                ax.add_patch(Ellipse((bx + side * 0.016 * s, top - 0.02 * s - j * 0.032 * s), 0.026 * s, 0.040 * s, angle=-side * 25,
                                     facecolor=PAL[6], edgecolor=INK, linewidth=0.5, zorder=z + 0.2))
        ax.add_patch(Ellipse((bx, top + 0.012 * s), 0.024 * s, 0.040 * s, facecolor=PAL[6], edgecolor=INK, linewidth=0.5, zorder=z + 0.2))


def ground(ax, x0, x1, y, z=2):
    ax.plot([x0, x1], [y, y], color=MUTED, lw=1.2, zorder=z, solid_capstyle="round")


# --------------------------------------------------------------------- studies, time
def doc_stack(ax, cx, cy, s=1.0, cols=(PAL[1], PAL[6], PAL[4]), z=3):
    """Stack of papers (one study each)."""
    w, h = 0.30 * s, 0.38 * s
    for k, col in enumerate(cols):
        x, y = cx - w / 2 + (k - 1) * 0.07 * s, cy - h / 2 - (k - 1) * 0.06 * s
        card(ax, x, y, w, h, "white", r=0.015 * s, shadow=0, lw=1.1, z=z + k * 0.1)
        ax.add_patch(Rectangle((x + 0.03 * s, y + h - 0.085 * s), w - 0.06 * s, 0.05 * s, facecolor=col, edgecolor="none", zorder=z + k * 0.1 + 0.01))
        for j in range(4):
            ax.plot([x + 0.035 * s, x + w - (0.035 + (0.06 if j == 3 else 0)) * s], [y + h - (0.13 + 0.055 * j) * s] * 2, color=COAST, lw=1.4, zorder=z + k * 0.1 + 0.01)


def calendar(ax, cx, cy, s=1.0, z=3):
    w, h = 0.40 * s, 0.38 * s
    x, y = cx - w / 2, cy - h / 2
    card(ax, x, y, w, h, "white", r=0.03 * s, shadow=0.02 * s, lw=1.1, z=z)
    ax.add_patch(FancyBboxPatch((x, y + h - 0.09 * s), w, 0.09 * s, boxstyle=f"round,pad=0,rounding_size={0.03 * s}", facecolor=PAL[0], edgecolor=INK, linewidth=1.1, zorder=z + 0.1))
    for xx in (x + 0.10 * s, x + w - 0.10 * s):
        ax.add_patch(FancyBboxPatch((xx - 0.012 * s, y + h - 0.05 * s), 0.024 * s, 0.10 * s, boxstyle=f"round,pad=0,rounding_size={0.01 * s}", facecolor=LIGHT, edgecolor=INK, linewidth=0.9, zorder=z + 0.2))
    for i in range(3):
        for j in range(4):
            on = (i == 2 and j >= 2)
            ax.add_patch(Rectangle((x + 0.045 * s + j * 0.085 * s, y + 0.035 * s + i * 0.075 * s), 0.055 * s, 0.05 * s,
                                   facecolor=PAL[6] if on else LIGHT, edgecolor=INK if on else "none", linewidth=0.6, zorder=z + 0.1))


# --------------------------------------------------------------------- data sheets and covariance planes
def iso_sheet(ax, cx, cy, s=1.0, rows=6, cols=4, filled=None, hold=(), seed=0, z=3, thick=0.04):
    """Data table lying in isometric view; held-out rows are outlined in rose."""
    rng = np.random.RandomState(seed)
    if filled is None:
        filled = rng.rand(rows, cols) > 0.33
    cw, chh = 0.16, 0.12
    a, b = cols * cw, rows * chh
    P = iso_proj(cx - (a - b) * C30 * s / 2, cy - (a + b) * S30 * s / 2, s)
    _poly(ax, [P(0, 0, -thick), P(a, 0, -thick), P(a, 0, 0), P(0, 0, 0)], LIGHT, 1.0, lw=0.9, z=z)
    _poly(ax, [P(0, 0, -thick), P(0, b, -thick), P(0, b, 0), P(0, 0, 0)], RULE, 1.0, lw=0.9, z=z)
    for i in range(rows):                 # i = 0 is the front row
        for j in range(cols):
            x0, y0 = j * cw, i * chh
            _poly(ax, [P(x0, y0), P(x0 + cw, y0), P(x0 + cw, y0 + chh), P(x0, y0 + chh)], PAL[3] if filled[i][j] else "white", 1.0, lw=0.7, z=z + 0.1)
    for i in hold:
        y0 = i * chh
        _poly(ax, [P(0, y0), P(a, y0), P(a, y0 + chh), P(0, y0 + chh)], "none", lw=2.4, ec=PAL[0], z=z + 0.3)
    return P, a, b


def iso_plane(ax, P, n, M, z, cmap=DIV_CMAP, size=0.62):
    c = size / n
    for i in range(n):
        for j in range(n):
            p = _poly(ax, [P(j * c, i * c), P((j + 1) * c, i * c), P((j + 1) * c, (i + 1) * c), P(j * c, (i + 1) * c)],
                      cmap(0.5 + 0.5 * M[i, j]), 1.0, ec="white", lw=0.6, z=z)
            p.set_gid("numeric_map")
    _poly(ax, [P(0, 0), P(size, 0), P(size, size), P(0, size)], "none", lw=1.2, z=z + 0.1)


def two_level(ax, cx, cy, s=1.0, n=5, gap=0.42, z=3):
    """Two stacked isometric covariance planes: between studies (top) and within studies (bottom)."""
    rng = np.random.RandomState(5)
    mats = []
    for _ in range(2):
        A = rng.randn(n, n); S = A @ A.T; d = np.sqrt(np.diag(S)); mats.append(S / np.outer(d, d))
    size = 0.62
    base_y = cy - ((2 * size) * S30 + gap) * s / 2
    Pl = iso_proj(cx, base_y, s)
    Pu = iso_proj(cx, base_y + gap * s, s)
    iso_plane(ax, Pl, n, mats[1], z)
    for (u, v) in ((0, 0), (size, 0), (0, size), (size, size)):
        (x0, y0), (x1, y1) = Pl(u, v), Pu(u, v)
        ax.plot([x0, x1], [y0, y1], color=MUTED, lw=0.9, ls=(0, (2, 2)), zorder=z + 0.05)
    iso_plane(ax, Pu, n, mats[0], z + 0.2)
    return Pu(size, 0), Pl(size, 0)          # right corners (for labels)


# --------------------------------------------------------------------- N cycle and predictive densities
POOL_COL = {"ON": PAL[2], "NH4": PAL[6], "NO3": PAL[1]}


def ncycle(ax, cx, cy, s=1.0, measured=(), gnr_total=False, lw=2.4, z=4, pool_r=0.15):
    """Org N -> NH4+ -> NO3- with the six partitioned fluxes as arcs.
    Measured fluxes are drawn in their colour, others as grey dashed arcs.
    `gnr_total` adds the total-nitrification arrow (GNR measured, partition unknown)."""
    P = {"ON": (cx - 0.62 * s, cy), "NH4": (cx, cy), "NO3": (cx + 0.62 * s, cy)}
    r = pool_r * s
    arcs = {"GNM": ("ON", "NH4", -0.45), "INH4": ("NH4", "ON", -0.45), "GNRa": ("NH4", "NO3", -0.45), "DNRA": ("NO3", "NH4", -0.45),
            "GNRh": ("ON", "NO3", -0.55), "INO3": ("NO3", "ON", -0.55)}
    for f, (a, b, rad) in arcs.items():
        on = f in measured
        (x0, y0), (x1, y1) = P[a], P[b]
        up = x1 > x0
        ang = np.radians(55 if abs(rad) < 0.5 else 72)
        dx = 1 if up else -1
        sgn = 1 if up else -1
        p0 = (x0 + dx * r * np.cos(ang), y0 + sgn * r * np.sin(ang)); p1 = (x1 - dx * r * np.cos(ang), y1 + sgn * r * np.sin(ang))
        _arrow(ax, p0, p1, color=FLUX_COL[f] if on else COAST, lw=lw if on else 1.4, ms=12 if on else 10,
               ls="-" if on else (0, (3, 2)), z=z, rad=rad)
    if gnr_total:
        _arrow(ax, (P["NH4"][0] + r * 1.05, cy), (P["NO3"][0] - r * 1.05, cy), color=FLUX_COL["GNR"], lw=lw, ms=12, z=z + 0.1)
    for k, col in POOL_COL.items():
        ax.add_patch(Circle(P[k], r, facecolor=_rgba(col, 0.85), edgecolor=INK, linewidth=1.3, zorder=z + 0.5))
        ax.add_patch(Circle((P[k][0] - 0.35 * r, P[k][1] + 0.35 * r), 0.28 * r, facecolor=_rgba("white", 0.75), edgecolor="none", zorder=z + 0.6))
    return P


def densities(ax, cx, cy, s=1.0, specs=None, truth=0.12, z=3):
    """Predictive densities narrowing toward the measured value (dotted line)."""
    specs = specs or [(-0.10, 0.34, PAL[1]), (0.18, 0.20, PAL[3]), (0.11, 0.10, PAL[7])]
    W, H = 0.86 * s, 0.42 * s
    xs = np.linspace(-1, 1, 160)
    x0, y0 = cx - W / 2, cy - H / 2
    peak = max(1 / sd for _, sd, _ in specs)
    for m, sd, col in specs:
        yv = np.exp(-0.5 * ((xs - m) / sd) ** 2) / sd / peak
        ax.fill_between(x0 + (xs + 1) / 2 * W, y0, y0 + yv * H, color=_rgba(col, 0.35), lw=0, zorder=z)
        ax.plot(x0 + (xs + 1) / 2 * W, y0 + yv * H, color=col, lw=2.0, zorder=z + 0.1)
    ax.plot([x0, x0 + W], [y0, y0], color=INK, lw=1.2, zorder=z + 0.2)
    xt = x0 + (truth + 1) / 2 * W
    ax.plot([xt, xt], [y0, y0 + 1.06 * H], color=INK, lw=1.1, ls=(0, (1.5, 1.5)), zorder=z + 0.2)


def die(ax, cx, cy, s=1.0, z=3):
    """Isometric die (random assignment)."""
    a = 0.30
    P = iso_proj(cx, cy - (a + a * S30 * 2) * s / 2, s)
    _poly(ax, [P(0, 0, 0), P(0, a, 0), P(0, a, a), P(0, 0, a)], "white", 1.0, lw=1.1, z=z)
    _poly(ax, [P(0, 0, 0), P(a, 0, 0), P(a, 0, a), P(0, 0, a)], LIGHT, 1.0, lw=1.1, z=z)
    _poly(ax, [P(0, 0, a), P(a, 0, a), P(a, a, a), P(0, a, a)], "white", 1.0, lw=1.1, z=z)
    dot = lambda p: ax.add_patch(Ellipse(p, 0.045 * s, 0.028 * s, facecolor=PAL[0], edgecolor=INK, linewidth=0.5, zorder=z + 0.1))
    for u, v in ((0.5, 0.5),):
        dot(P(u * a, v * a, a))
    for u, v in ((0.25, 0.25), (0.75, 0.75)):
        dot(P(0, u * a, v * a))
    for u, v in ((0.25, 0.25), (0.5, 0.5), (0.75, 0.75)):
        dot(P(u * a, 0, v * a))
