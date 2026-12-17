"""hp-FEM solver: plane wave hitting a periodic, partially absorbing rough coast.

Problem (one period 0 < x < L, sea above the coast Gamma):
    Laplace(u) + k^2 u = 0                in the sea
    du/dn = i k alpha u                    on Gamma (n points out of the sea)
    u = u_inc + u_s, u_inc = exp(-i k y)   normal incidence, unit amplitude
    u_s outgoing (first-order ABC on top when only m = 0 propagates,
                  otherwise a perfectly matched layer)
    u periodic in x

The mesh is graded geometrically towards every re-entrant corner of the
coast (NGSolve RefineHP), and uniform polynomial order p is used, so the
error falls exponentially in the number of unknowns.

Outputs: absorption A_surf = (alpha/L) * int_Gamma |u|^2 ds (exact identity)
and A_flux = 1 - sum_m |R_m|^2 k_ym/k from the reflected Floquet modes.
Their difference is a check on discretisation and boundary-truncation error.
"""
import time
import numpy as np
from netgen.geom2d import SplineGeometry
import ngsolve as ng

from prefractal import reentrant_vertices, perimeter


def build_geometry(pts, ytop, ypml=None, maxh_coast=None):
    L = pts[-1, 0] - pts[0, 0]
    geo = SplineGeometry()
    sing = set(reentrant_vertices(pts).tolist())
    ids = []
    for i, (x, y) in enumerate(pts):
        kw = {}
        if maxh_coast is not None:
            kw["maxh"] = maxh_coast
        ids.append(geo.AppendPoint(float(x), float(y), hpref=(i in sing), **kw))
    # coast: left to right, sea (domain 1) on the left
    for i in range(len(pts) - 1):
        geo.Append(["line", ids[i], ids[i + 1]], leftdomain=1, rightdomain=0, bc="coast")
    p_rt = geo.AppendPoint(L, ytop)
    p_lt = geo.AppendPoint(0.0, ytop)
    seg_r = geo.Append(["line", ids[-1], p_rt], leftdomain=1, rightdomain=0, bc="side")
    geo.Append(["line", ids[0], p_lt], leftdomain=0, rightdomain=1, bc="side", copy=seg_r)
    if ypml is None:
        geo.Append(["line", p_rt, p_lt], leftdomain=1, rightdomain=0, bc="top")
    else:
        p_rp = geo.AppendPoint(L, ypml)
        p_lp = geo.AppendPoint(0.0, ypml)
        geo.Append(["line", p_lt, p_rt], leftdomain=2, rightdomain=1, bc="interface")
        seg_rp = geo.Append(["line", p_rt, p_rp], leftdomain=2, rightdomain=0, bc="side")
        geo.Append(["line", p_lt, p_lp], leftdomain=0, rightdomain=2, bc="side", copy=seg_rp)
        geo.Append(["line", p_rp, p_lp], leftdomain=2, rightdomain=0, bc="top")
        geo.SetMaterial(2, "pml")
    geo.SetMaterial(1, "sea")
    return geo


def solve_coast(pts, k, alpha, **kw):
    """Solve one configuration; returns (dict of results, (mesh, gfu, uinc))."""
    res, extra = solve_coast_multi(pts, k, [alpha], **kw)
    return res[0], extra


def _mesh_with_retry(geo, h_bulk, tries=4):
    last = None
    for t in range(tries):
        try:
            return geo.GenerateMesh(maxh=h_bulk * (0.93 ** t), grading=0.3 - 0.03 * t)
        except Exception as e:  # netgen occasionally fails; perturb and retry
            last = e
    raise last


def solve_coast_multi(pts, k, alphas, order=5, hp_levels=4, hp_factor=0.15,
                      ppw=None, gap=None, use_pml=None, pml_alpha=None,
                      n_sample=512, verbose=False):
    """Solve for several absorption parameters on one mesh; returns (list of dicts, extra)."""
    t0 = time.time()
    L = float(pts[-1, 0] - pts[0, 0])
    lam = 2 * np.pi / k
    ymax = float(pts[:, 1].max())
    n_prop = int(np.floor(k * L / (2 * np.pi) + 1e-12))  # highest propagating order
    if use_pml is None:
        use_pml = n_prop >= 1
    if gap is None:
        # evanescent orders decay at least like exp(-kappa_1 * gap)
        kap1 = np.sqrt(max((2 * np.pi * (n_prop + 1) / L) ** 2 - k ** 2, 1e-12))
        gap = max(18.0 / kap1, 0.5 * lam if use_pml else 0.0, 0.5 * L)
    ytop = ymax + gap
    ypml = ytop + lam if use_pml else None
    # bulk mesh size: about 3 elements per wavelength at order >= 4
    h_bulk = min(lam / 3.0, L / 4.0, gap / 2.0) if ppw is None else lam / ppw
    geo = build_geometry(pts, ytop, ypml)
    ngmesh = _mesh_with_retry(geo, h_bulk)
    mesh = ng.Mesh(ngmesh)
    if hp_levels > 0:
        mesh.RefineHP(hp_levels, hp_factor)
    if use_pml:
        a_pml = pml_alpha if pml_alpha is not None else 3j
        mesh.SetPML(ng.pml.HalfSpace(point=(0, ytop), normal=(0, 1), alpha=a_pml), "pml")

    fes = ng.Periodic(ng.H1(mesh, order=order, complex=True))
    u, v = fes.TnT()
    y = ng.y
    uinc = ng.exp(-1j * k * y)
    grad_uinc = ng.CoefficientFunction((0, -1j * k * uinc))
    nrm = ng.specialcf.normal(2)

    ys = ymax + 0.5 * gap
    xs = (np.arange(n_sample) + 0.5) * L / n_sample
    mips = [mesh(float(xx), ys) for xx in xs]
    t_mesh = time.time() - t0
    results = []
    gfu = None
    for alpha in alphas:
        t1 = time.time()
        a = ng.BilinearForm(fes, symmetric=True)
        a += ng.grad(u) * ng.grad(v) * ng.dx - k ** 2 * u * v * ng.dx
        a += -1j * k * alpha * u * v * ng.ds("coast")
        if not use_pml:
            a += -1j * k * u * v * ng.ds("top")
        f = ng.LinearForm(fes)
        f += (1j * k * alpha * uinc - grad_uinc * nrm) * v * ng.ds("coast")
        with ng.TaskManager():
            a.Assemble()
            f.Assemble()
            gfu = ng.GridFunction(fes)
            gfu.vec.data = a.mat.Inverse(fes.FreeDofs(), inverse="sparsecholesky") * f.vec

        utot = gfu + uinc
        A_surf = alpha / L * ng.Integrate(ng.Norm(utot) ** 2, mesh, ng.BND,
                                          definedon=mesh.Boundaries("coast")).real

        # reflected Floquet amplitudes on a line between the coast and the top
        us = np.array([gfu(mp) for mp in mips])
        cm = np.fft.fft(us) / n_sample  # coefficient of exp(+i 2 pi m x / L)
        refl = 0.0
        modes = []
        for m in range(-n_prop, n_prop + 1):
            kx = 2 * np.pi * m / L
            ky = np.sqrt(k ** 2 - kx ** 2)
            Rm = cm[m % n_sample] * np.exp(-1j * ky * ys)
            refl += abs(Rm) ** 2 * ky / k
            modes.append((m, Rm))
        out = dict(L=L, k=k, alpha=alpha, order=order, hp_levels=hp_levels,
                   ndof=fes.ndof, nel=mesh.ne, A_surf=A_surf, A_flux=1.0 - refl,
                   R0=modes[n_prop][1], n_prop=n_prop, perim=perimeter(pts),
                   use_pml=use_pml, time=t_mesh / len(alphas) + time.time() - t1)
        if verbose:
            print(out)
        results.append(out)
    return results, (mesh, gfu, uinc)


if __name__ == "__main__":
    # sanity check: straight coast, exact R0 = (1 - alpha)/(1 + alpha)
    pts = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]])
    for k in (0.5, 20.0):
        for alpha in (0.1, 0.5, 1.0):
            res, _ = solve_coast(pts, k, alpha, order=5, hp_levels=0)
            R_exact = (1 - alpha) / (1 + alpha)
            A_exact = 1 - R_exact ** 2
            print(f"k={k:5.1f} alpha={alpha:.2f}  A_surf={res['A_surf']:.8f} "
                  f"A_flux={res['A_flux']:.8f} exact={A_exact:.8f}  "
                  f"R0={res['R0']:.6f} (exact {R_exact:.6f})  pml={res['use_pml']} ndof={res['ndof']}")
