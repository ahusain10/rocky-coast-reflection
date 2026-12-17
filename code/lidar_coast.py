"""Coastline contours from a lidar DEM, their ruler (divider) lengths, D and perimeter gain G.

usage: python -P -E lidar_coast.py <tile.tif> <site> <xmin> <xmax> <ymin> <ymax> [levels...]
  The window (in the tile CRS, metres) should contain one stretch of coast.
  Levels are elevations in the DEM's vertical datum (NAVD88 for USGS 3DEP).
Outputs in ../results/lidar/<site>_*: contour coordinates (.npz), ruler table (.csv), figure (.png).

Definitions
  L(r)  length of the coastline measured with a ruler of length r (divider method)
  D     from L(r) ~ r^(1-D), fitted over a band of rulers
  G(l, Lq) = L(l) / L(Lq): perimeter gain between scales l and Lq; this is the G of the
        impedance-matching law, measured directly without assuming self-similarity.
"""
import os, sys, csv
import numpy as np
import rasterio
from rasterio.windows import from_bounds
import contourpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "lidar")
os.makedirs(OUT, exist_ok=True)
RULERS = 2.0 ** np.arange(0, 12)  # 1 m ... 2048 m


def read_window(path, xmin, xmax, ymin, ymax):
    with rasterio.open(path) as src:
        win = from_bounds(xmin, ymin, xmax, ymax, src.transform)
        z = src.read(1, window=win, masked=True).astype("float64").filled(np.nan)
        tr = src.window_transform(win)
    ny, nx = z.shape
    x = tr.c + tr.a * (np.arange(nx) + 0.5)
    y = tr.f + tr.e * (np.arange(ny) + 0.5)
    return x, y, z


def main_contour(x, y, z, level, min_len=500.0):
    """Longest contour line at `level` plus all closed loops longer than min_len (islands)."""
    gen = contourpy.contour_generator(x, y, z, name="serial", line_type="Separate")
    lines = gen.lines(level)
    lens = [np.sum(np.hypot(*np.diff(l, axis=0).T)) for l in lines]
    if not lines:
        return None, []
    i = int(np.argmax(lens))
    others = [l for l, L in zip(lines, lens) if L >= min_len and l is not lines[i]]
    return lines[i], others


def divider_length(pts, r):
    """Divider (ruler) length of a polyline with ruler r: number of steps * r + remainder."""
    p = pts[0]
    i = 0
    n = len(pts)
    steps = 0
    while True:
        # find first vertex j > i with |pts[j] - p| >= r
        d = np.hypot(pts[i + 1:, 0] - p[0], pts[i + 1:, 1] - p[1])
        far = np.nonzero(d >= r)[0]
        if len(far) == 0:
            return steps * r + float(np.hypot(*(pts[-1] - p)))
        j = i + 1 + far[0]
        # intersection of circle |q - p| = r with segment pts[j-1] -> pts[j]
        a, b = pts[j - 1], pts[j]
        dvec = b - a
        f = a - p
        A = dvec @ dvec
        B = 2 * f @ dvec
        C = f @ f - r * r
        disc = max(B * B - 4 * A * C, 0.0)
        t = (-B + np.sqrt(disc)) / (2 * A)
        t = min(max(t, 0.0), 1.0)
        p = a + t * dvec
        i = j - 1
        steps += 1


def fit_D(r, L, lo, hi):
    m = (r >= lo) & (r <= hi)
    s = np.polyfit(np.log(r[m]), np.log(L[m]), 1)[0]
    return 1.0 - s


def apply_closures(x, y, z, boxes):
    """Raise the DEM inside closing boxes (creek/estuary mouths), so the contour crosses the mouth
    along the box edge instead of running up the valley (standard coastline closing convention)."""
    for (x0, x1, y0, y1) in boxes:
        mx = (x >= x0) & (x <= x1)
        my = (y >= y0) & (y <= y1)
        z[np.ix_(my, mx)] = 100.0
    return z


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("close=")]
    boxes = [tuple(map(float, b.split(","))) for a in sys.argv[1:] if a.startswith("close=")
             for b in a[6:].split(";") if b]
    path, site = args[0], args[1]
    xmin, xmax, ymin, ymax = map(float, args[2:6])
    levels = [float(v) for v in args[6:]] or [1.0, 2.0, 3.0, 5.0, 10.0]
    x, y, z = read_window(path, xmin, xmax, ymin, ymax)
    if boxes:
        z = apply_closures(x, y, z, boxes)
        print(f"closing boxes: {boxes}")
    print(f"{site}: window {z.shape}, nodata {np.mean(np.isnan(z)):.2f}, z {np.nanmin(z):.2f}..{np.nanmax(z):.2f}")
    rows, curves = [], {}
    for lev in levels:
        line, islands = main_contour(x, y, z, lev)
        if line is None:
            continue
        curves[lev] = line
        L = np.array([divider_length(line, r) for r in RULERS])
        chord = float(np.hypot(*(line[-1] - line[0])))
        D_small = fit_D(RULERS, L, 2, 32)      # sub-wavelength band for swell
        D_large = fit_D(RULERS, L, 64, 1024)   # super-wavelength band
        G = {f"G_2_{q}": L[RULERS == 2][0] / L[RULERS == q][0] for q in (8, 16, 32, 64)}
        row = dict(site=site, level=lev, n_vertices=len(line), length_1m=L[0], chord=chord,
                   D_2_32=D_small, D_64_1024=D_large, n_islands=len(islands), **G)
        row.update({f"L_{int(r)}": l for r, l in zip(RULERS, L)})
        rows.append(row)
        print(f"  z={lev:5.1f} m: L(1 m)={L[0] / 1000:6.2f} km chord={chord / 1000:5.2f} km "
              f"D[2-32 m]={D_small:.3f} D[64-1024 m]={D_large:.3f} "
              f"G(2->16 m)={G['G_2_16']:.3f} G(2->32 m)={G['G_2_32']:.3f} islands>{500} m: {len(islands)}")
    with open(os.path.join(OUT, f"{site}_rulers.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(os.path.join(OUT, f"{site}_contours.npz"),
                        **{f"z{lev:g}": c for lev, c in curves.items()})

    fig, ax = plt.subplots(1, 2, figsize=(15, 6.5))
    ext = (x[0], x[-1], y[-1], y[0])
    ax[0].imshow(np.where(np.isnan(z), np.nan, np.clip(z, 0, 30)), cmap="terrain", extent=ext,
                 vmin=-5, vmax=30)
    cols = plt.cm.plasma(np.linspace(0, 0.85, len(curves)))
    for c, (lev, line) in zip(cols, curves.items()):
        ax[0].plot(line[:, 0], line[:, 1], color=c, lw=0.6, label=f"{lev:g} m")
    ax[0].set_aspect("equal")
    ax[0].legend(fontsize=8)
    ax[0].set_title(f"{site}: contours (NAVD88)")
    ax[0].ticklabel_format(useOffset=False, style="plain")
    for c, r in zip(cols, rows):
        Ls = np.array([r[f"L_{int(q)}"] for q in RULERS])
        ax[1].loglog(RULERS, Ls / Ls[-1], "o-", color=c, ms=4,
                     label=f"{r['level']:g} m: D(2-32)={r['D_2_32']:.2f}, D(64-1024)={r['D_64_1024']:.2f}")
    ax[1].axvspan(2, 32, color="0.9", zorder=0)
    ax[1].set_xlabel("ruler r (m)")
    ax[1].set_ylabel("L(r) / L(2048 m)")
    ax[1].set_title("divider lengths (grey: sub-wavelength band for swell)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{site}_overview.png"), dpi=120)
    print("saved", os.path.join(OUT, f"{site}_overview.png"))


if __name__ == "__main__":
    main()
