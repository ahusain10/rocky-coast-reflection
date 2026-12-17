"""hp-FEM wave absorption on real coastline pieces (runs in .venv with NGSolve).

For each piece from make_pieces.py (levels MHW, MHW+1 and the 8 m-smoothed MHW baseline):
normal-incidence plane wave, wavelength = the site's 10 m-depth swell wavelength, Robin coast
du/dn = i k alpha u on both the real piece ("coast") and the flat padding ("flat"), periodic cell,
PML above. Reports A_piece = (alpha / chord) * int_piece |u|^2 ds (absorbed fraction of the energy
incident on the piece's width), the whole-cell A_surf and the Floquet-flux check A_flux.
usage: ..\\.venv\\Scripts\\python.exe solve_real.py [site ...] [--order=4] [--test]
Writes ../results/real_solver/solve_<site>.csv
"""
import os, sys, json, time, csv
import numpy as np
from netgen.geom2d import SplineGeometry
import ngsolve as ng

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prefractal import reentrant_vertices

PIECES = os.path.join(HERE, "..", "results", "real_solver", "pieces")
OUT = os.path.join(HERE, "..", "results", "real_solver")
ALPHAS = [0.05, 0.1, 0.2, 0.5]


def build(pts, ytop, ypml, hp=True):
    P = pts[-1, 0]
    geo = SplineGeometry()
    sing = set(reentrant_vertices(pts).tolist()) if hp else set()
    ids = [geo.AppendPoint(float(x), float(y), hpref=(i in sing)) for i, (x, y) in enumerate(pts)]
    n = len(pts) - 1
    for i in range(n):
        bc = "flat" if i in (0, n - 1) else "coast"
        geo.Append(["line", ids[i], ids[i + 1]], leftdomain=1, rightdomain=0, bc=bc)
    p_rt, p_lt = geo.AppendPoint(P, ytop), geo.AppendPoint(0.0, ytop)
    p_rp, p_lp = geo.AppendPoint(P, ypml), geo.AppendPoint(0.0, ypml)
    seg_r = geo.Append(["line", ids[-1], p_rt], leftdomain=1, rightdomain=0, bc="side")
    geo.Append(["line", ids[0], p_lt], leftdomain=0, rightdomain=1, bc="side", copy=seg_r)
    geo.Append(["line", p_lt, p_rt], leftdomain=2, rightdomain=1, bc="interface")
    seg_rp = geo.Append(["line", p_rt, p_rp], leftdomain=2, rightdomain=0, bc="side")
    geo.Append(["line", p_lt, p_lp], leftdomain=0, rightdomain=2, bc="side", copy=seg_rp)
    geo.Append(["line", p_rp, p_lp], leftdomain=2, rightdomain=0, bc="top")
    geo.SetMaterial(1, "sea")
    geo.SetMaterial(2, "pml")
    return geo


def solve_piece(pts, lam, chord, order=4, ppw=6, hp_levels=2, n_sample=2048):
    t0 = time.time()
    k = 2 * np.pi / lam
    P = float(pts[-1, 0])
    ymax = float(pts[:, 1].max())
    gap = 1.0 * lam
    ytop, ypml = ymax + gap, ymax + gap + lam
    geo = build(pts, ytop, ypml)
    ngmesh = None
    for t in range(4):
        try:
            ngmesh = geo.GenerateMesh(maxh=lam / ppw * (0.93 ** t), grading=0.3 - 0.03 * t)
            break
        except Exception as e:
            err = e
    if ngmesh is None:
        raise err
    mesh = ng.Mesh(ngmesh)
    if hp_levels:
        mesh.RefineHP(hp_levels, 0.15)
    mesh.SetPML(ng.pml.HalfSpace(point=(0, ytop), normal=(0, 1), alpha=3j), "pml")
    fes = ng.Periodic(ng.H1(mesh, order=order, complex=True))
    u, v = fes.TnT()
    uinc = ng.exp(-1j * k * ng.y)
    grad_uinc = ng.CoefficientFunction((0, -1j * k * uinc))
    nrm = ng.specialcf.normal(2)
    ys = ymax + 0.5 * gap
    xs = (np.arange(n_sample) + 0.5) * P / n_sample
    mips = [mesh(float(x), ys) for x in xs]
    n_prop = int(np.floor(k * P / (2 * np.pi)))
    out = []
    for alpha in ALPHAS:
        a = ng.BilinearForm(fes, symmetric=True)
        a += ng.grad(u) * ng.grad(v) * ng.dx - k ** 2 * u * v * ng.dx
        a += -1j * k * alpha * u * v * ng.ds("coast|flat")
        f = ng.LinearForm(fes)
        f += (1j * k * alpha * uinc - grad_uinc * nrm) * v * ng.ds("coast|flat")
        with ng.TaskManager():
            a.Assemble()
            f.Assemble()
            gfu = ng.GridFunction(fes)
            gfu.vec.data = a.mat.Inverse(fes.FreeDofs(), inverse="sparsecholesky") * f.vec
        utot = gfu + uinc
        I_coast = ng.Integrate(ng.Norm(utot) ** 2, mesh, ng.BND, definedon=mesh.Boundaries("coast")).real
        I_flat = ng.Integrate(ng.Norm(utot) ** 2, mesh, ng.BND, definedon=mesh.Boundaries("flat")).real
        us = np.array([gfu(mp) for mp in mips])
        cm = np.fft.fft(us) / n_sample
        refl = sum(abs(cm[m % n_sample] * np.exp(-1j * np.sqrt(k * k - (2 * np.pi * m / P) ** 2) * ys)) ** 2
                   * np.sqrt(k * k - (2 * np.pi * m / P) ** 2) / k for m in range(-n_prop, n_prop + 1))
        out.append(dict(alpha=alpha, A_piece=alpha * I_coast / chord, A_surf=alpha * (I_coast + I_flat) / P,
                        A_flux=1.0 - refl, ndof=fes.ndof, n_prop=n_prop))
    for o in out:
        o["time"] = (time.time() - t0) / len(out)
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    order = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--order=")), 4))
    test = "--test" in sys.argv
    meta = json.load(open(os.path.join(PIECES, "pieces.json")))
    sites = args or list(meta)
    for site in sites:
        lam = meta[site]["wavelength"]
        arr = np.load(os.path.join(PIECES, f"{site}.npz"))
        rows = []
        for info in meta[site]["pieces"]:
            key = f"p{info['piece']}_{info['level']}"
            if test and info["piece"] > 0:
                continue
            res = solve_piece(arr[key], lam, info["chord"], order=order)
            for r in res:
                rows.append(dict(site=site, piece=info["piece"], level=info["level"], chord=info["chord"],
                                 G_arc=info["G_arc"], wavelength=lam, order=order, **r))
            r2 = next(r for r in res if r["alpha"] == 0.2)
            print(f"{site:16s} p{info['piece']} {info['level']:9s} ndof={r2['ndof']:7d} "
                  f"A(0.2)={r2['A_piece']:.4f} [flat {4 * 0.2 / 1.44:.4f}] balance={abs(r2['A_surf'] - r2['A_flux']):.1e} "
                  f"t={r2['time'] * len(res):.0f}s", flush=True)
        name = f"solve_{site}{'_test' if test else ''}{'' if order == 4 else f'_p{order}'}.csv"
        with open(os.path.join(OUT, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
