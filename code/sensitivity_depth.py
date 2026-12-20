"""Sensitivity of the mild-slope gain to the model choices (piece 0 of every site, MHW, theta = 0 and 30).

Compares the baseline run (h_min 2 m, smoothing 10 m, offshore gap 1 lambda10, order 4) with tagged runs
from solve_depth.py: hmin1, hmin3 (depth floor), sig5, sig20 (seabed smoothing), gap2 (offshore gap),
p5 (polynomial order 5: discretisation check).
usage: python -P -E sensitivity_depth.py  ->  ../results/real_solver_depth/sensitivity.csv
"""
import os, csv, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(HERE, "..", "results", "real_solver_depth")
TAGS = [("hmin1", "depth floor 1 m"), ("hmin3", "depth floor 3 m"), ("sig5", "seabed smoothing 5 m"),
        ("sig20", "seabed smoothing 20 m"), ("gap2", "offshore gap 2 wavelengths"), ("p5", "polynomial order 5")]


def load(tag):
    R = {}
    for f in glob.glob(os.path.join(RD, "solve_*.csv")):
        base = os.path.basename(f)[len("solve_"):-len(".csv")]
        if tag and not base.endswith("_" + tag):
            continue
        # the baseline is solve_<site>.csv: skip the variants, the alpha = 0.3 runs and the ruler checks
        if not tag and any(base.endswith("_" + t) for t in [t for t, _ in TAGS] + ["a03", "tol025", "tol100", "tol200"]):
            continue
        for r in csv.DictReader(open(f)):
            R[(r["site"], int(r["piece"]), r["geom"], float(r["theta"]), float(r["alpha"]))] = r
    return R


def gain(R, s, th, a):
    k, ks = (s, 0, "MHW", th, a), (s, 0, "STR_MHW", th, a)
    if k not in R or ks not in R:
        return np.nan, np.nan
    r, st = R[k], R[ks]
    P, L = float(r["P"]), float(r["chord"])
    An = (float(r["A_cell"]) * P - float(st["A_cell"]) * (P - L)) / L
    return An / float(st["A_cell"]), An


def main():
    base = load("")
    sites = sorted(set(k[0] for k in base))
    out = []
    print(f"{'variant':28s} {'theta':>5s} {'alpha':>5s} {'median gain':>11s} {'baseline':>9s} {'median |rel. change|':>21s} {'max':>6s}  n")
    for tag, lab in TAGS:
        R = load(tag)
        if not R:
            print(f"{lab:28s} (not run)")
            continue
        for th in (0.0, 30.0):
            for a in (0.05, 0.2):
                g0, g1 = [], []
                for s in sites:
                    x0, _ = gain(base, s, th, a)
                    x1, _ = gain(R, s, th, a)
                    if np.isfinite(x0) and np.isfinite(x1):
                        g0.append(x0)
                        g1.append(x1)
                g0, g1 = np.array(g0), np.array(g1)
                if len(g0) == 0:
                    continue
                rel = np.abs(g1 / g0 - 1)
                out.append(dict(variant=tag, label=lab, theta=th, alpha=a, n=len(g0), gain_median=np.median(g1),
                                gain_baseline=np.median(g0), rel_change_median=np.median(rel), rel_change_max=rel.max()))
                print(f"{lab:28s} {th:5.0f} {a:5.2f} {np.median(g1):11.3f} {np.median(g0):9.3f} {np.median(rel):21.4f} {rel.max():6.3f}  {len(g0)}")
    if out:
        with open(os.path.join(RD, "sensitivity.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
            w.writeheader()
            w.writerows(out)


if __name__ == "__main__":
    main()
