"""Shoreline-resolution (ruler) check of the mild-slope results (system Python).

The coastline stretches are simplified (Douglas-Peucker) at a ruler of 0.5 m in all runs of the paper.
Here one stretch per site (20) is re-cut at 0.25 m (close to the full 1 m lidar contour), 1 m and 2 m
(make_pieces.py --tol=... --out=pieces_tolXXX) and solved with solve_depth.py (tags tol025, tol100, tol200;
real and straight coast, angles 0 and 30 deg, alpha 0.05, 0.2, 0.3, 0.5). Compares, against the 0.5 m
baseline: the stretch's length ratio, the absorption gain, the reflected fraction, and the length law.
usage: python -P -E resolution_check.py  ->  ../results/real_solver_depth/resolution.csv
"""
import os, csv, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)
from sites import SITES
RS = os.path.join(HERE, "..", "results", "real_solver")
RD = os.path.join(HERE, "..", "results", "real_solver_depth")
VARIANTS = [("tol025", "pieces_tol025", 0.25), ("", "pieces", 0.5), ("tol100", "pieces_tol100", 1.0), ("tol200", "pieces_tol200", 2.0)]
ALPHAS = (0.05, 0.2, 0.3, 0.5)
THETAS = (0.0, 30.0)


def length_ratios(folder):
    meta = json.load(open(os.path.join(RS, folder, "pieces.json")))
    out = {}
    for s in meta:
        arr = np.load(os.path.join(RS, folder, f"{s}.npz"))
        i = next(i for i in meta[s]["pieces"] if i["piece"] == 0 and i["level"] == "MHW")
        pts = arr["p0_MHW"][1:-1]
        out[s] = float(np.sum(np.hypot(*np.diff(pts, axis=0).T)) / i["chord"])
    return out


def load(tag):
    """Stretch 0 results for a ruler variant (tag) or, for tag '', the 0.5 m baseline (main run + alpha 0.3 run)."""
    names = [s["name"] for s in SITES]
    files = [os.path.join(RD, f"solve_{n}_{tag}.csv") for n in names] if tag else \
        [os.path.join(RD, f"solve_{n}.csv") for n in names] + [os.path.join(RD, f"solve_{n}_a03.csv") for n in names]
    R = {}
    for f in files:
        if not os.path.exists(f):
            continue
        for r in csv.DictReader(open(f)):
            if int(r["piece"]) == 0 and r["geom"] in ("MHW", "STR_MHW"):
                R[(r["site"], r["geom"], float(r["theta"]), round(float(r["alpha"]), 3))] = r
    return R

def net(R, s, th, a):
    k, ks = (s, "MHW", th, a), (s, "STR_MHW", th, a)
    if k not in R or ks not in R:
        return np.nan, np.nan
    r, st = R[k], R[ks]
    P, L = float(r["P"]), float(r["chord"])
    An = (float(r["A_cell"]) * P - float(st["A_cell"]) * (P - L)) / L
    return An, float(st["A_cell"])


def main():
    G = {v[0]: length_ratios(v[1]) for v in VARIANTS}
    R = {v[0]: load(v[0]) for v in VARIANTS}
    sites = sorted(G[""])
    rows = []
    print("ruler  G/G(0.5) | gain change vs 0.5 m (median |.|, max) and reflected-fraction change (median, max), by alpha")
    for tag, _, tol in VARIANTS:
        gr = np.array([G[tag][s] / G[""][s] for s in sites])
        line = f"{tol:4.2f} m  {np.median(gr):.3f} |"
        for a in ALPHAS:
            dg, dr, law_err = [], [], []
            for s in sites:
                for th in THETAS:
                    An, As = net(R[tag], s, th, a)
                    Ab, Asb = net(R[""], s, th, a)
                    if np.isfinite(An) and np.isfinite(Ab):
                        dg.append(An / As / (Ab / Asb) - 1)
                        dr.append((1 - An) - (1 - Ab))
                        x = a * G[tag][s]
                        law = As * (4 * x / (1 + x) ** 2) / (4 * a / (1 + a) ** 2)
                        law_err.append(An / law)
            dg, dr, law_err = map(np.array, (dg, dr, law_err))
            if len(dg):
                rows.append(dict(ruler_m=tol, alpha=a, n=len(dg), G_ratio_median=float(np.median(gr)),
                                 gain_change_median=float(np.median(dg)), gain_change_abs_median=float(np.median(np.abs(dg))),
                                 gain_change_abs_max=float(np.max(np.abs(dg))), refl_change_median=float(np.median(dr)),
                                 refl_change_abs_max=float(np.max(np.abs(dr))), fem_over_law_median=float(np.median(law_err))))
                line += f" a={a:g}: {100 * np.median(dg):+.1f}% (max {100 * np.max(np.abs(dg)):.1f}%), dR {np.median(dr):+.3f}; FEM/law {np.median(law_err):.2f} |"
        print(line)
    with open(os.path.join(RD, "resolution.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("saved", os.path.join(RD, "resolution.csv"))


if __name__ == "__main__":
    main()
