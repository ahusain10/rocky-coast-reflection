"""Length-to-chord ratio of rocky coastlines (system Python): US topobathy sites and Norwegian lidar.

The length ratio G of an ~800 m-chord stretch is the length of its high-water line (Douglas-Peucker 0.5 m,
as for the solver pieces) divided by its chord. It is the only geometric input of the length law
(Eq. 1 with G = length/chord), which reproduces the solver's absorption for alpha >= 0.2.
- US: every valid stretch of the MHW line at the 20 sites (not only the 4 solved per site).
- Norway: national 1 m lidar DTM (Kartverket, WCS 1.0.0 GeoTIFF, EPSG:25833); the sea is flattened, so the
  shoreline is the contour 0.5 m above the flattened sea level. Ten exposed rocky coasts, 3 x 3 km windows.
usage: python -P -E length_ratio.py [us] [norway]  ->  ../results/length_ratio/{us,norway}.csv
"""
import os, sys, csv, json, time, subprocess
import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.warp import transform as warp_transform

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sites import SITES
from coast_v2 import coastal_surface, longest_contour
from make_pieces import orient, to_frame, settle_ends, simplify, cumlen, TOL, C2, RAW

OUT = os.path.join(HERE, "..", "results", "length_ratio")
NO_RAW = os.path.join(HERE, "..", "data", "raw", "norway")
CHORD = 800.0
NO_WCS = "https://wcs.geonorge.no/skwms1/wcs.hoyde-dtm-nhm-25833"
NORWAY = [  # name, lat, lon (window centre), setting
    ("lindesnes", 57.983, 7.048, "Precambrian gneiss; southernmost cape"),
    ("eigeroy", 58.432, 5.872, "anorthosite; exposed outer coast"),
    ("sotra", 60.150, 5.000, "gneiss; outer coast west of Bergen"),
    ("stad", 62.195, 5.120, "gneiss; exposed peninsula"),
    ("hustadvika", 62.960, 7.000, "gneiss; skerry coast"),
    ("aa_lofoten", 67.879, 12.979, "granite; Lofoten, southern tip of Moskenesoya"),
    ("andoya", 69.290, 16.030, "gneiss; outer coast"),
    ("nordkapp", 71.171, 25.784, "metasediments; North Cape cliffs"),
    ("vardo", 70.371, 31.106, "metasediments; Barents Sea coast"),
    ("tjome", 59.065, 10.420, "granite; Verdens Ende, Skagerrak"),
    ("karmoy", 59.300, 5.190, "phyllite/gneiss; outer coast"),
]


def stretches(line, min_frac=0.6):
    """All non-overlapping valid ~CHORD stretches along a line (as make_pieces.site_pieces, single level)."""
    s0 = cumlen(line)
    out, start = [], 0.0
    while start < s0[-1] - CHORD:
        i = int(np.searchsorted(s0, start))
        far = np.nonzero(np.hypot(*(line[i:] - line[i]).T) >= CHORD)[0]
        if len(far) == 0:
            break
        j = i + int(far[0])
        ij = settle_ends(line, i, j, min_frac * CHORD)
        if ij:
            i, j = ij
            p, L = to_frame(line[i:j + 1])
            q = simplify(p, TOL)
            out.append((float(cumlen(q)[-1] / L), L))
            start = s0[j]
        else:
            start += 50.0
    return out


def us():
    datums = json.load(open(os.path.join(HERE, "..", "results", "tide_datums.json")))
    rows = []
    for s in SITES:
        mhw = s["datum"][1] if "datum" in s else datums[s["tide"]][1]
        cont = np.load(os.path.join(C2, f"{s['name']}_contours.npz"))
        with rasterio.open(os.path.join(RAW, f"{s['name']}.tif")) as src:
            z, inv = src.read(1), ~src.transform
        line = orient(cont["MHW"], z, inv, mhw)
        st = stretches(line)
        rows += [dict(region="California" if s["ds"] != "maine" else "Maine", site=s["name"], G=g, chord=L) for g, L in st]
        print(f"{s['name']:16s} stretches {len(st):3d}  G median {np.median([g for g, _ in st]):.2f}", flush=True)
    return rows


def fetch_norway(name, lat, lon, half=1500.0, tile=1000.0):
    os.makedirs(NO_RAW, exist_ok=True)
    out = os.path.join(NO_RAW, f"{name}.tif")
    if os.path.exists(out):
        return out
    x, y = warp_transform("EPSG:4326", "EPSG:25833", [lon], [lat])
    x0, y0 = np.floor(x[0] - half), np.floor(y[0] - half)
    parts = []
    n = int(2 * half / tile)
    for a in range(n):
        for b in range(n):
            bx, by = x0 + a * tile, y0 + b * tile
            f = os.path.join(NO_RAW, f"{name}_{a}{b}.tif")
            url = (f"{NO_WCS}?service=WCS&version=1.0.0&request=GetCoverage&coverage=nhm_dtm_topo_25833&crs=EPSG:25833"
                   f"&bbox={bx:.0f},{by:.0f},{bx + tile:.0f},{by + tile:.0f}&width={int(tile)}&height={int(tile)}&format=GeoTIFF")
            ok = False
            for attempt in range(4):
                subprocess.run([("curl.exe" if os.name == "nt" else "curl"), "-s", "-L", "--max-time", "120", "--max-filesize", "50000000", "-o", f, url])
                try:  # a valid GeoTIFF (all-sea tiles compress to a few kB), not an error page
                    with rasterio.open(f) as t_:
                        ok = t_.width == int(tile)
                except Exception:
                    ok = False
                if ok:
                    break
                time.sleep(5)
            if not ok:
                raise RuntimeError(f"{name}: tile {a}{b} could not be fetched")
            parts.append(f)
            time.sleep(1.0)
    srcs = [rasterio.open(p) for p in parts]
    arr, tr = merge(srcs)
    prof = srcs[0].profile
    prof.update(height=arr.shape[1], width=arr.shape[2], transform=tr, count=1, compress="deflate", tiled=True)
    for s_ in srcs:
        s_.close()
    with rasterio.open(out, "w", **prof) as dst:
        dst.write(arr[0], 1)
    for p in parts:
        os.remove(p)
    return out


def norway():
    rows = []
    for name, lat, lon, setting in NORWAY:
        try:
            f = fetch_norway(name, lat, lon)
        except RuntimeError as e:
            print(e)
            continue
        with rasterio.open(f) as src:
            z = src.read(1).astype(float)
            tr = src.transform
        x = tr.c + tr.a * (np.arange(z.shape[1]) + 0.5)
        y = tr.f + tr.e * (np.arange(z.shape[0]) + 0.5)
        flat = z[np.abs(z - np.round(z, 2)) < 1e-9]
        near0 = np.abs(z) < 0.3  # the flattened sea surface sits at about 0 m (NN2000)
        sea0 = float(np.median(z[near0])) if near0.mean() > 0.01 else 0.0
        level = sea0 + 0.5
        zm, kept = coastal_surface(z, level)
        line, closed, _ = longest_contour(x, y, zm, level)
        if line is None or kept.mean() < 0.05:
            print(f"{name:12s} no open-ocean shoreline found (sea fraction {kept.mean():.2f})")
            continue
        # orient with the sea on the left: build a pixel-index inverse for orient()
        line = orient(line, zm, ~tr, level)
        st = stretches(line)
        if not st:
            print(f"{name:12s} no valid stretches")
            continue
        rows += [dict(region="Norway", site=name, G=g, chord=L, setting=setting, level=level) for g, L in st]
        print(f"{name:12s} sea level {sea0:+.2f} m, contour {level:+.2f} m, sea fraction {kept.mean():.2f}, "
              f"stretches {len(st):2d}, G median {np.median([g for g, _ in st]):.2f}", flush=True)
    return rows


def save(rows, name):
    os.makedirs(OUT, exist_ok=True)
    keys = sorted(set().union(*[r.keys() for r in rows]), key=["region", "site", "G", "chord", "setting", "level"].index)
    with open(os.path.join(OUT, f"{name}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    want = sys.argv[1:] or ["us", "norway"]
    if "us" in want:
        save(us(), "us")
    if "norway" in want:
        save(norway(), "norway")
