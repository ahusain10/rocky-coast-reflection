"""Automated rocky-coast geometry from topobathymetric DEMs (no hydro-flattening).

For each site (sites.py) and each tidal level (MSL, MHW, MHW+0.5, +1, +2 m):
  1. sea = z < level; the open ocean is the largest connected sea region;
  2. disconnected water (lakes, lagoons) is turned into land;
  3. long narrow channels (creeks, estuaries) are cut: sea pixels farther than R_KEEP from
     water that is at least 2*R_OPEN wide are turned into land (short coves/surge channels stay);
  4. the coast is the longest contour of the modified surface at `level`;
  5. ruler (divider) lengths L(r), D in bands, local D per octave, perimeter gains G.
usage: python -P -E coast_v2.py [site ...]
Writes ../results/coast_v2/<site>.csv, contours .npz, all_sites.csv, and contact_sheet.png.
"""
import os, sys, csv, json
import numpy as np
import rasterio
import contourpy
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sites import SITES, SPARE
from lidar_coast import divider_length, fit_D

RAW = os.path.join(HERE, "..", "data", "raw", "topobathy")
OUT = os.path.join(HERE, "..", "results", "coast_v2")
DATUMS = os.path.join(HERE, "..", "results", "tide_datums.json")
RULERS = 2.0 ** np.arange(0, 12)
R_OPEN, R_KEEP = 30.0, 120.0
OFFSETS = [("MSL", None), ("MHW", 0.0), ("MHW+0.5", 0.5), ("MHW+1", 1.0), ("MHW+2", 2.0)]


def load(site):
    with rasterio.open(os.path.join(RAW, f"{site}.tif")) as src:
        z = src.read(1).astype("float64")
        tr = src.transform
    x = tr.c + tr.a * (np.arange(z.shape[1]) + 0.5)
    y = tr.f + tr.e * (np.arange(z.shape[0]) + 0.5)
    return x, y, z


def coastal_surface(z, level):
    """Return z modified so that only the open ocean (minus long narrow channels) lies below level."""
    # gaps (outside the survey swath): give each gap pixel the elevation of the nearest measured
    # pixel, so offshore gaps read as sea and inland gaps as land, even when one gap touches both
    gaps = np.isnan(z)
    zf = z
    if gaps.any():
        inds = ndimage.distance_transform_edt(gaps, return_distances=False, return_indices=True)
        zf = z[tuple(inds)]
    gap_is_sea = gaps & (zf < level)
    sea = zf < level
    lab, n = ndimage.label(sea)
    if n == 0:
        return z, np.zeros_like(sea)
    sizes = ndimage.sum(sea, lab, index=np.arange(1, n + 1))
    ocean = lab == (1 + int(np.argmax(sizes)))
    d_in = ndimage.distance_transform_edt(ocean)
    core = d_in >= R_OPEN
    opened = (ndimage.distance_transform_edt(~core) <= R_OPEN) & ocean
    kept = (ndimage.distance_transform_edt(~opened) <= R_KEEP) & ocean
    zm = np.where(gaps, np.where(gap_is_sea, level - 10.0, level + 50.0), z)
    zm = np.where(sea & ~kept, level + 50.0, zm)  # lakes, lagoons and cut channels -> land
    return zm, kept


def longest_contour(x, y, zm, level, min_island=50.0):
    lines = contourpy.contour_generator(x, y, zm, name="serial", line_type="Separate").lines(level)
    if not lines:
        return None, [], 0.0
    lens = np.array([np.sum(np.hypot(*np.diff(l, axis=0).T)) for l in lines])
    i = int(np.argmax(lens))
    closed = [l for k, l in enumerate(lines) if k != i and lens[k] >= min_island
              and np.hypot(*(l[-1] - l[0])) < 1.0]
    return lines[i], closed, float(sum(np.sum(np.hypot(*np.diff(l, axis=0).T)) for l in closed))


def analyse(site, datum):
    msl, mhw = datum
    x, y, z = load(site["name"])
    rows, curves = [], {}
    for tag, off in OFFSETS:
        level = msl if off is None else mhw + off
        zm, kept = coastal_surface(z, level)
        line, islands, isl_len = longest_contour(x, y, zm, level)
        if line is None or len(line) < 50:
            continue
        curves[tag] = line
        L = np.array([divider_length(line, r) for r in RULERS])
        Dloc = 1.0 - np.diff(np.log(L)) / np.log(2.0)
        row = dict(site=site["name"], level_tag=tag, z=level, above_mhw=level - mhw,
                   length_km=L[0] / 1000, chord_km=float(np.hypot(*(line[-1] - line[0]))) / 1000,
                   n_islands=len(islands), island_len_km=isl_len / 1000,
                   D_4_32=fit_D(RULERS, L, 4, 32), D_8_64=fit_D(RULERS, L, 8, 64),
                   D_64_1024=fit_D(RULERS, L, 64, 1024),
                   G_4_16=L[2] / L[4], G_4_32=L[2] / L[5], G_4_64=L[2] / L[6])
        row.update({f"L_{int(r)}": v for r, v in zip(RULERS, L)})
        row.update({f"Dloc_{int(np.sqrt(a * b))}": d for a, b, d in zip(RULERS[:-1], RULERS[1:], Dloc)})
        rows.append(row)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{site['name']}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(os.path.join(OUT, f"{site['name']}_contours.npz"), **curves)
    return rows, (x, y, z, curves)


def main():
    datums = json.load(open(DATUMS))
    want = sys.argv[1:]
    sites = [s for s in SITES + SPARE if (not want and s in SITES) or s["name"] in want]
    allrows, sheet = [], []
    for s in sites:
        if not os.path.exists(os.path.join(RAW, f"{s['name']}.tif")):
            print(f"{s['name']:16s} no data")
            continue
        datum = tuple(s["datum"]) if "datum" in s else tuple(datums[s["tide"]])
        rows, extra = analyse(s, datum)
        allrows += rows
        sheet.append((s["name"], extra))
        r0 = next((r for r in rows if r["level_tag"] == "MHW"), rows[0])
        print(f"{s['name']:16s} MHW={datum[1]:5.2f} L={r0['length_km']:5.2f} km chord={r0['chord_km']:4.2f} "
              f"D4-32={r0['D_4_32']:.3f} D64-1k={r0['D_64_1024']:.3f} G4-16={r0['G_4_16']:.3f} "
              f"islands={r0['n_islands']}", flush=True)
    if not want:
        with open(os.path.join(OUT, "all_sites.csv"), "w", newline="") as fh:
            keys = list(allrows[0].keys())
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(allrows)
    # contact sheet for visual QA
    n = len(sheet)
    cols = 4
    rws = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rws, cols, figsize=(6 * cols, 6.3 * rws), squeeze=False)
    for ax in np.ravel(axs)[n:]:
        ax.axis("off")
    for ax, (name, (x, y, z, curves)) in zip(np.ravel(axs), sheet):
        ext = (x[0], x[-1], y[-1], y[0])
        ax.imshow(np.clip(z, -15, 40), cmap="terrain", vmin=-15, vmax=40, extent=ext)
        if "MHW" in curves:
            c = curves["MHW"]
            ax.plot(c[:, 0], c[:, 1], "r-", lw=0.9)
        ax.set_title(name, fontsize=13)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
    fig.tight_layout()
    tag = "contact_sheet" if not want else "contact_" + "_".join(want)
    fig.savefig(os.path.join(OUT, f"{tag}.png"), dpi=110)
    print("saved", os.path.join(OUT, f"{tag}.png"))


if __name__ == "__main__":
    main()
