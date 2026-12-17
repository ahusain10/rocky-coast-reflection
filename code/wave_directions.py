"""Directional wave climate per site from the NDBC buoys (mean wave direction MWD, hourly, 2015-2019).

For each site's buoy: power-weighted histogram (weight Hs^2 Tp, proportional to deep-water wave power) of
the direction the waves come from, in 5-degree bins, with the power-weighted mean peak period per bin.
The analysis (analyze_depth.py) turns this into each piece's distribution of incidence angle at its
offshore depth h0 (Snell refraction over straight parallel contours from deep water).
usage: python -P -E wave_directions.py  ->  ../results/real_solver_depth/wave_directions.json
"""
import os, sys, gzip, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sites import SITES
from wave_climate import year_file

OUT = os.path.join(HERE, "..", "results", "real_solver_depth", "wave_directions.json")
BIN = 5.0


def read(f):
    rows = []
    with gzip.open(f, "rt") as fh:
        head = fh.readline().replace("#", "").split()
        if not all(c in head for c in ("WVHT", "DPD", "MWD")):
            return rows, 0
        iw, ip, idr = head.index("WVHT"), head.index("DPD"), head.index("MWD")
        n_wave = 0
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.split()
            if len(p) != len(head):
                continue
            h, t, d = float(p[iw]), float(p[ip]), float(p[idr])
            if 0 < h < 90 and 0 < t < 90:
                n_wave += 1
                if 0 <= d <= 360:
                    rows.append((h, t, d % 360.0))
    return rows, n_wave


def load(station):
    out, n_all, yrs = [], 0, []
    for block in (range(2015, 2020), range(2010, 2015), range(2020, 2024)):
        for y in block:
            f = year_file(station, y)
            if f:
                r, n = read(f)
                if len(r) > 2000:
                    out += r
                    n_all += n
                    yrs.append(y)
        if len(yrs) >= 3:
            break
    return np.array(out), n_all, yrs


def main():
    res, cache = {}, {}
    for s in SITES:
        b = s["buoy"]
        if b not in cache:
            cache[b] = load(b)
        a, n_all, yrs = cache[b]
        if len(a) == 0:
            print(f"{s['name']:16s} {b}: no direction data")
            continue
        hs, tp, d = a.T
        w = hs ** 2 * tp
        edges = np.arange(0, 360 + BIN, BIN)
        idx = np.minimum((d // BIN).astype(int), len(edges) - 2)
        W = np.bincount(idx, weights=w, minlength=len(edges) - 1)
        WT = np.bincount(idx, weights=w * tp, minlength=len(edges) - 1)
        Tbin = np.where(W > 0, WT / np.maximum(W, 1e-12), np.nan)
        dmean = float(np.degrees(np.arctan2((w * np.sin(np.radians(d))).sum(), (w * np.cos(np.radians(d))).sum())) % 360)
        res[s["name"]] = dict(buoy=b, years=yrs, n=len(a), frac_with_direction=len(a) / max(n_all, 1),
                              bin_deg=BIN, centres=(edges[:-1] + BIN / 2).tolist(), weight=(W / W.sum()).tolist(),
                              T=[None if np.isnan(x) else float(x) for x in Tbin], power_mean_direction=dmean)
        print(f"{s['name']:16s} buoy {b} {min(yrs)}-{max(yrs)} n={len(a)} ({len(a) / max(n_all, 1):.0%} with MWD) "
              f"power-mean direction from {dmean:5.1f} deg", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
