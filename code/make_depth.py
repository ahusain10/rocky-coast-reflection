"""Seabed elevation around every coastline piece, for the mild-slope solver (system Python: rasterio).

For each piece found by make_pieces.site_pieces (same pieces, same order), samples the topobathy DEM
(bilinear, gaps filled with the nearest measured pixel) on a regular DX grid in the piece's own frame:
x along the chord (piece start at x = 0, end at x = L), y towards the sea. The grid reaches XE beyond
each end and YE seaward of the piece's outermost point, enough for the solver's padding, offshore gap
and depth taper. Also records the true bearing of the piece's seaward normal (for wave directions).
usage: python -P -E make_depth.py  ->  ../results/real_solver/depth/<site>.npz + depth.json
"""
import os, sys, csv, json
import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sites import SITES
from make_pieces import site_pieces, to_frame, simplify, TOL, OUT as PIECES

OUT = os.path.join(HERE, "..", "results", "real_solver", "depth")
DX = 2.0


def bearing(lon1, lat1, lon2, lat2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    yy = np.sin(dl) * np.cos(p2)
    xx = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return float(np.degrees(np.arctan2(yy, xx)) % 360.0)


def main():
    wave = {r["site"]: float(r["wavelength_10m"]) for r in csv.DictReader(open(os.path.join(HERE, "..", "results", "wave_climate.csv")))}
    datums = json.load(open(os.path.join(HERE, "..", "results", "tide_datums.json")))
    old = json.load(open(os.path.join(PIECES, "pieces.json")))
    os.makedirs(OUT, exist_ok=True)
    meta = {}
    for s in SITES:
        name = s["name"]
        lam = wave[name]
        mhw, z, tr, c0, c1, found = site_pieces(s, datums)
        with rasterio.open(os.path.join(HERE, "..", "data", "raw", "topobathy", f"{name}.tif")) as src:
            crs = src.crs
        gaps = ~np.isfinite(z)
        zf = z.astype("float64")
        cud = os.path.join(HERE, "..", "data", "raw", "cudem", f"{name}.tif")
        offset, filled = None, 0.0
        if gaps.any() and os.path.exists(cud):
            # fill lidar gaps from CUDEM, shifted by the median lidar - CUDEM difference over the seabed
            with rasterio.open(cud) as cs:
                zc = cs.read(1).astype("float64")
            both = np.isfinite(zf) & np.isfinite(zc) & (zf < mhw - 1.0)
            offset = float(np.median(zf[both] - zc[both])) if both.sum() > 1000 else 0.0
            use = gaps & np.isfinite(zc)
            zf[use] = zc[use] + offset
            filled = float(use.mean())
            gaps = ~np.isfinite(zf)
        if gaps.any():
            inds = ndimage.distance_transform_edt(gaps, return_distances=False, return_indices=True)
            zf = zf[tuple(inds)]
        inv = ~tr
        oldp = np.load(os.path.join(PIECES, f"{name}.npz"))
        XE, YE = 0.6 * lam + 20.0, 2.2 * lam + 20.0
        arrays, info = {}, []
        for k, (i, j, i1, j1) in enumerate(found):
            for tag, line, a_i, b_i, level in (("MHW", c0, i, j, mhw), ("MHW+1", c1, i1, j1, mhw + 1.0)):
                piece = line[a_i:b_i + 1]
                p, L = to_frame(piece)
                q = simplify(p, TOL)
                # consistency with the stored solver pieces (same cut, same simplification)
                ref = oldp[f"p{k}_{tag}"]
                same = len(ref) == len(q) + 2 and np.allclose(ref[1:-1] - ref[1] + q[0], q, atol=1e-6)
                a = piece[0].astype(float)
                c, sn = (piece[-1] - piece[0]) / L
                xs = np.arange(-XE, L + XE + DX, DX)
                ys = np.arange(q[:, 1].min() - 10.0, q[:, 1].max() + YE + DX, DX)
                X, Y = np.meshgrid(xs, ys)
                WX = a[0] + X * c - Y * sn
                WY = a[1] + X * sn + Y * c
                col, row = inv * (WX.ravel(), WY.ravel())
                col, row = np.asarray(col) - 0.5, np.asarray(row) - 0.5
                outside = (col < -0.5) | (col > z.shape[1] - 0.5) | (row < -0.5) | (row > z.shape[0] - 0.5)
                zg = ndimage.map_coordinates(zf, [row, col], order=1, mode="nearest").reshape(X.shape)
                gg = ndimage.map_coordinates(gaps.astype(float), [row, col], order=0, mode="nearest").reshape(X.shape) > 0.5
                outside = outside.reshape(X.shape)
                # true bearing of the seaward normal (sea is on the left of the piece direction)
                mid = 0.5 * (piece[0] + piece[-1])
                tip = mid + 100.0 * np.array([-sn, c])
                lon, lat = warp_transform(crs, "EPSG:4326", [mid[0], tip[0]], [mid[1], tip[1]])
                key = f"p{k}_{tag}"
                arrays[key + "_z"] = zg.astype("float32")
                inside = (Y >= 0) & (X >= 0) & (X <= L)
                info.append(dict(piece=k, level=tag, level_z=level, chord=L, x0=float(xs[0]), y0=float(ys[0]),
                                 dx=DX, nx=len(xs), ny=len(ys), origin=[float(a[0]), float(a[1])], dir=[float(c), float(sn)],
                                 normal_bearing=bearing(lon[0], lat[0], lon[1], lat[1]), lon=float(lon[0]), lat=float(lat[0]),
                                 gap_frac=float(gg[inside].mean()), outside_frac=float(outside[inside].mean()),
                                 same_as_solver_piece=bool(same)))
        np.savez_compressed(os.path.join(OUT, f"{name}.npz"), **arrays)
        meta[name] = dict(wavelength_10m=lam, mhw=mhw, cudem_offset=offset, cudem_filled_frac=filled, pieces=info)
        bad = [d["piece"] for d in info if not d["same_as_solver_piece"]]
        print(f"{name:16s} pieces={len(found)} "
              + (f"CUDEM fill {filled:.2f} offset {offset:+.2f} m  " if offset is not None else "")
              + "normal bearings "
              + " ".join(f"{d['normal_bearing']:.0f}" for d in info if d["level"] == "MHW")
              + f"  gap {max(d['gap_frac'] for d in info):.2f} outside {max(d['outside_frac'] for d in info):.2f}"
              + (f"  MISMATCH {bad}" if bad else ""), flush=True)
    json.dump(meta, open(os.path.join(OUT, "depth.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
