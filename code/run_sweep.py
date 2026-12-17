"""Parameter sweeps of absorption A(D, alpha, kL) on prefractal coasts.

usage: python run_sweep.py sub   -> sub-wavelength sweep (kL <= 1), Koch, both orientations
       python run_sweep.py rand  -> random midpoint-displacement coasts, kL = 0.3
       python run_sweep.py super -> super-wavelength sweep (kL >> 1), Koch
Writes ../results/sweep_<name>.csv (one row per run; a failed geometry is logged and skipped).
"""
import sys, csv, os, time, traceback
import numpy as np
from prefractal import koch_coast, koch_stats, midpoint_coast, perimeter
from helmholtz_coast import solve_coast_multi

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(OUT, exist_ok=True)

Ds = [1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.45, 1.5, 1.55]
ALPHAS = [0.05, 0.1, 0.2, 0.35, 0.5]


def theory(alpha, G):
    aG = alpha * G
    return 4 * aG / (1 + aG) ** 2


def run(name, groups, order=4, levels=4, ppw=None):
    path = os.path.join(OUT, f"sweep_{name}.csv")
    fields = ["family", "orient", "seed", "D", "n", "kL", "alpha", "G", "ell", "kaLp",
              "A_surf", "A_flux", "A_theory", "order", "ndof", "time"]
    t0 = time.time()
    nrun = 0
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for i, g in enumerate(groups):
            try:
                res, _ = solve_coast_multi(g["pts"], g["k"], g["alphas"], order=order,
                                           hp_levels=levels, ppw=ppw)
            except Exception:
                print(f"FAILED group {i}: {g['family']} D={g['D']} n={g['n']} k={g['k']}")
                traceback.print_exc()
                continue
            for r in res:
                a, G = r["alpha"], g["G"]
                row = dict(family=g["family"], orient=g.get("orient", ""), seed=g.get("seed", ""),
                           D=g["D"], n=g["n"], kL=g["k"], alpha=a, G=G, ell=g["ell"],
                           kaLp=g["k"] * a * G, A_surf=r["A_surf"], A_flux=r["A_flux"],
                           A_theory=theory(a, G), order=order, ndof=r["ndof"], time=r["time"])
                w.writerow(row)
                nrun += 1
            fh.flush()
            worst = max(abs(r["A_surf"] - theory(r["alpha"], g["G"])) for r in res)
            bal = max(abs(r["A_surf"] - r["A_flux"]) for r in res)
            print(f"[{i + 1}/{len(groups)}] {g['family']}/{g.get('orient', '')}{g.get('seed', '')} "
                  f"D={g['D']:.2f} n={g['n']} kL={g['k']:.2f} G={g['G']:.2f} "
                  f"max|A-theory|={worst:.4f} max|balance|={bal:.1e} ndof={res[0]['ndof']}", flush=True)
    print(f"done {name}: {nrun} runs in {time.time() - t0:.0f}s -> {path}")


def sub_groups():
    gs = []
    for orient in ("land", "sea"):
        for n in (4, 5):
            for D in Ds:
                pts = koch_coast(D, n, into=orient)
                st = koch_stats(D, n)
                for kL in (0.1, 0.3, 1.0):
                    gs.append(dict(family="koch", orient=orient, D=D, n=n, k=kL, alphas=ALPHAS,
                                   pts=pts, G=st["G"], ell=st["ell"]))
    return gs


def rand_groups():
    gs = []
    n = 9  # 512 segments
    for amp in (0.08, 0.25):
        for D in (1.1, 1.2, 1.3, 1.4, 1.5):
            for seed in range(4):
                pts = midpoint_coast(D, n, seed=seed, amp=amp)
                gs.append(dict(family="mpd", orient=f"amp{amp:g}", seed=seed, D=D, n=n, k=0.3,
                               alphas=[0.05, 0.1, 0.2, 0.5], pts=pts, G=perimeter(pts),
                               ell=1.0 / 2 ** n))
    return gs


def super_groups():
    gs = []
    n = 5
    for D in Ds:
        pts = koch_coast(D, n, into="land")
        st = koch_stats(D, n)
        for kL in (5.0, 15.0, 40.0):
            gs.append(dict(family="koch", orient="land", D=D, n=n, k=kL,
                           alphas=[0.05, 0.1, 0.2, 0.5], pts=pts, G=st["G"], ell=st["ell"]))
    return gs


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "sub"
    groups = {"sub": sub_groups, "rand": rand_groups, "super": super_groups}[which]()
    if which == "super":
        # p = 5 and 6 elements per wavelength: energy balance ~1e-7 (tested at kL = 15)
        run(which, groups, order=5, ppw=6)
    else:
        run(which, groups)
