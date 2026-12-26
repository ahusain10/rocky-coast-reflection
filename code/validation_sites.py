"""Coastline stretches centred on field reflection measurements (system Python: rasterio).

Sites (Monterey Peninsula, all on the monterey_pg topobathy window):
  hopkins     Hopkins Marine Station, R^2 ~ 0.08 (O'Brien 2019, NPS thesis)          -> calibration
  china_rock  ROXSI 2022 China Rock array origin (Marques et al. 2025, JPO)           -> validation
  asilomar    ROXSI 2022 Asilomar array origin (Marques et al. 2025, JPO)             -> validation
  (ROXSI reflection 3-6%: Marques et al. 2025 and Acevedo-Ramirez et al. 2026, both citing Collins et al. 2024)
For each: the MHW contour from coast_v2 is cut into an ~800 m-chord stretch centred on the site (ends
settled as in make_pieces), simplified at 0.5 m, and the topobathy is sampled on a 2 m grid in the
stretch's frame (as in make_depth). Output: ../results/real_solver/validation/{sites.npz, sites.json}
usage: python -P -E validation_sites.py
"""
import os, sys, csv, json
import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sites import SITES
from make_pieces import orient, to_frame, settle_ends, simplify, pad, cumlen, TOL, C2, RAW
from make_depth import bearing, DX

OUT = os.path.join(HERE, "..", "results", "real_solver", "validation")
CHORD = 800.0


def dms(d, m, s):
    return d + m / 60 + s / 3600


POINTS = [
    ("hopkins", 36.6216, -121.9043, 0.08, "O'Brien 2019 (NPS thesis), Hopkins Marine Station; R^2 ~ 0.08", "calibration"),
    ("china_rock", dms(36, 36, 15.8928), -dms(121, 57, 33.8134), 0.045, "Marques et al. 2025 JPO / Collins et al. 2024: 3-6%", "validation"),
    ("asilomar", dms(36, 37, 26.5187), -dms(121, 56, 25.1905), 0.045, "Marques et al. 2025 JPO / Collins et al. 2024: 3-6%", "validation"),
]


def main():
    site = next(s for s in SITES if s["name"] == "monterey_pg")
    lam = {r["site"]: float(r["wavelength_10m"]) for r in csv.DictReader(open(os.path.join(HERE, "..", "results", "wave_climate.csv")))}["monterey_pg"]
    datums = json.load(open(os.path.join(HERE, "..", "results", "tide_datums.json")))
    msl, mhw = tuple(datums[site["tide"]])
    cont = np.load(os.path.join(C2, "monterey_pg_contours.npz"))
    with rasterio.open(os.path.join(RAW, "monterey_pg.tif")) as src:
        z = src.read(1)
        tr, crs = src.transform, src.crs
    inv = ~tr
    c0 = orient(cont["MHW"], z, inv, mhw)
    zf = z.astype("float64")
    gaps = ~np.isfinite(zf)
    if gaps.any():
        zf = zf[tuple(ndimage.distance_transform_edt(gaps, return_distances=False, return_indices=True))]
    os.makedirs(OUT, exist_ok=True)
    arrays, meta = {}, {}
    for name, lat, lon, R2, src_txt, role in POINTS:
        x, y = warp_transform("EPSG:4326", crs, [lon], [lat])
        P = np.array([x[0], y[0]])
        ic = int(np.argmin(np.hypot(*(c0 - P).T)))
        dmin = float(np.hypot(*(c0[ic] - P)))
        # walk out along the line until the straight distance from the centre vertex is half a chord
        i = ic
        while i > 0 and np.hypot(*(c0[i] - c0[ic])) < CHORD / 2:
            i -= 1
        j = ic
        while j < len(c0) - 1 and np.hypot(*(c0[j] - c0[ic])) < CHORD / 2:
            j += 1
        ij = settle_ends(c0, i, j, 0.6 * CHORD)
        if ij is None:
            print(f"{name}: could not settle a valid stretch")
            continue
        i, j = ij
        piece = c0[i:j + 1]
        p, L = to_frame(piece)
        q = simplify(p, TOL)
        pts, Pper, e = pad(q, L, lam)
        a = piece[0].astype(float)
        c, sn = (piece[-1] - piece[0]) / L
        XE, YE = 0.6 * lam + 20.0, 2.2 * lam + 20.0
        xs = np.arange(-XE, L + XE + DX, DX)
        ys = np.arange(q[:, 1].min() - 10.0, q[:, 1].max() + YE + DX, DX)
        X, Y = np.meshgrid(xs, ys)
        col, row = inv * ((a[0] + X * c - Y * sn).ravel(), (a[1] + X * sn + Y * c).ravel())
        zg = ndimage.map_coordinates(zf, [np.asarray(row) - 0.5, np.asarray(col) - 0.5], order=1, mode="nearest").reshape(X.shape)
        mid = 0.5 * (piece[0] + piece[-1])
        tip = mid + 100.0 * np.array([-sn, c])
        lo, la = warp_transform(crs, "EPSG:4326", [mid[0], tip[0]], [mid[1], tip[1]])
        # where the site falls along the stretch (frame coordinate of its nearest coast vertex)
        s_site = float(((c0[ic] - a) @ np.array([c, sn])))
        arrays[f"{name}_pts"] = pts
        arrays[f"{name}_z"] = zg.astype("float32")
        G_arc = float(cumlen(p)[-1] / L)
        meta[name] = dict(lat=lat, lon=lon, R2_measured=R2, source=src_txt, role=role, chord=L, period=Pper, pad=e,
                          G_arc=G_arc, level_z=mhw, x0=float(xs[0]), y0=float(ys[0]), dx=DX, nx=len(xs), ny=len(ys),
                          normal_bearing=bearing(lo[0], la[0], lo[1], la[1]), site_offset_m=dmin, site_along_chord=s_site,
                          wavelength_10m=lam)
        print(f"{name:11s} chord {L:5.0f} m  arc/chord {G_arc:.2f}  seaward normal {meta[name]['normal_bearing']:.0f} deg  "
              f"site {dmin:.0f} m from the MHW line, at {s_site:.0f} m along the chord", flush=True)
    np.savez_compressed(os.path.join(OUT, "sites.npz"), **arrays)
    json.dump(meta, open(os.path.join(OUT, "sites.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
