"""p-convergence on a prefractal coast (Koch, D = 4/3, n generations)."""
import sys, json
import numpy as np
from prefractal import koch_coast, koch_stats
from helmholtz_coast import solve_coast

D = float(sys.argv[1]) if len(sys.argv) > 1 else 4 / 3
n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
k = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
alpha = float(sys.argv[4]) if len(sys.argv) > 4 else 0.2
levels = int(sys.argv[5]) if len(sys.argv) > 5 else 4

pts = koch_coast(D, n)
st = koch_stats(D, n)
print(f"D={D:.4f} n={n} k={k} alpha={alpha} G={st['G']:.4f} ell={st['ell']:.3e}")
rows = []
for p in (2, 3, 4, 5, 6, 7):
    res, _ = solve_coast(pts, k, alpha, order=p, hp_levels=levels)
    rows.append(dict(p=p, ndof=res["ndof"], A_surf=res["A_surf"], A_flux=res["A_flux"], t=res["time"]))
    print(f"p={p} ndof={res['ndof']:7d} A_surf={res['A_surf']:.10f} A_flux={res['A_flux']:.10f} "
          f"|diff|={abs(res['A_surf'] - res['A_flux']):.2e} t={res['time']:.1f}s", flush=True)
ref = rows[-1]["A_surf"]
for r in rows[:-1]:
    print(f"p={r['p']} ndof={r['ndof']:7d} err_vs_p7={abs(r['A_surf'] - ref):.3e}")
G = st["G"]
print("unscreened theory 4aG/(1+aG)^2 =", 4 * alpha * G / (1 + alpha * G) ** 2)
