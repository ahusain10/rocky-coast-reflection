"""Wave climate per site from NOAA NDBC buoy historical standard meteorological data.

usage: python -P -E wave_climate.py
Uses the buoy listed for each site in sites.py; years 2015-2019, falling back to 2010-2014 and
2020-2023 when a buoy has fewer than 3 years in the main window.
Writes ../results/wave_climate.csv: median Hs, 90th pct Hs, median dominant period Tp, mean wave
power (deep water, P = rho g^2 Hs^2 Te / (64 pi), Te = 0.9 Tp, kW/m), wavelength and 1/k at 10 m depth.
"""
import os, sys, gzip, csv, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sites import SITES, SPARE

RAW = os.path.join(HERE, "..", "data", "raw", "ndbc")
OUT = os.path.join(HERE, "..", "results", "wave_climate.csv")
RHO, G = 1025.0, 9.81


def k_of(T, h):
    w = 2 * np.pi / T
    k = w * w / G
    for _ in range(100):
        k = k - (G * k * np.tanh(k * h) - w * w) / (G * np.tanh(k * h) + G * k * h / np.cosh(k * h) ** 2)
    return k


def year_file(station, y):
    f = os.path.join(RAW, f"{station}h{y}.txt.gz")
    if os.path.exists(f):
        return f
    url = f"https://www.ndbc.noaa.gov/data/historical/stdmet/{station}h{y}.txt.gz"
    r = subprocess.run([("curl.exe" if os.name == "nt" else "curl"), "-s", "-L", "--fail", "-o", f, url], capture_output=True)
    if r.returncode != 0:
        if os.path.exists(f):
            os.remove(f)
        return None
    return f


def read(f):
    hs, tp = [], []
    with gzip.open(f, "rt") as fh:
        head = fh.readline().replace("#", "").split()
        if "WVHT" not in head or "DPD" not in head:
            return hs, tp
        iw, ip = head.index("WVHT"), head.index("DPD")
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.split()
            if len(p) != len(head):
                continue
            h, t = float(p[iw]), float(p[ip])
            if 0 < h < 90 and 0 < t < 90:
                hs.append(h)
                tp.append(t)
    return hs, tp


def load(station):
    os.makedirs(RAW, exist_ok=True)
    years_used, hs, tp = [], [], []
    for block in (range(2015, 2020), range(2010, 2015), range(2020, 2024)):
        for y in block:
            f = year_file(station, y)
            if f:
                h, t = read(f)
                if len(h) > 2000:
                    hs += h
                    tp += t
                    years_used.append(y)
        if len(years_used) >= 3:
            break
    return np.array(hs), np.array(tp), years_used


def main():
    rows, cache = [], {}
    for s in SITES + SPARE:
        b = s["buoy"]
        if b not in cache:
            cache[b] = load(b)
        hs, tp, yrs = cache[b]
        if len(hs) == 0:
            print(f"{s['name']:16s} buoy {b}: NO DATA")
            continue
        P = RHO * G ** 2 * hs ** 2 * (0.9 * tp) / (64 * np.pi) / 1000.0
        Tm = float(np.median(tp))
        k10 = k_of(Tm, 10.0)
        row = dict(site=s["name"], station=b, years=f"{min(yrs)}-{max(yrs)} ({len(yrs)} yr)", n=len(hs),
                   Hs_median=float(np.median(hs)), Hs_p90=float(np.percentile(hs, 90)), Tp_median=Tm,
                   P_mean_kW_m=float(P.mean()), wavelength_10m=2 * np.pi / k10, inv_k_10m=1 / k10)
        rows.append(row)
        print(f"{s['name']:16s} {b} {row['years']:16s} Hs50={row['Hs_median']:.2f} Hs90={row['Hs_p90']:.2f} "
              f"Tp50={Tm:4.1f} s P={row['P_mean_kW_m']:5.1f} kW/m lambda10={row['wavelength_10m']:4.0f} m "
              f"1/k={row['inv_k_10m']:4.1f} m", flush=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("saved", OUT)


if __name__ == "__main__":
    main()
