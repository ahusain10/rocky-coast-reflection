"""Mild-slope wave absorption on real coastline pieces over the real seabed, at any wave angle (.venv, NGSolve).

Model (Berkhoff mild-slope equation): div(c cg grad u) + k^2 c cg u = 0, k(x, y) from the linear dispersion
relation at the local depth h(x, y) for the site's median peak period T.
- Depth (make_depth.py): h = level - z from the topobathy (Maine gaps filled from CUDEM), floored at HMIN
  (the inshore surf / rock zone that the coast condition stands for) and Gaussian-smoothed over SIGMA so
  the mild-slope assumption holds. Over the flat padding the depth blends (cosine, width B) into the piece's
  laterally uniform cross-shore profile h_ref(y); offshore it tapers (cosine, 0.5 lambda0) to a uniform
  depth h0 = the median depth one 10 m-wavelength seaward of the piece, where the plane wave enters and a
  PML absorbs what is reflected.
- Coast: partially reflecting Robin condition du/dn = i k alpha u (local k), as in CGWAVE, with
  alpha = (1 - Kr)/(1 + Kr) for a straight-coast reflection coefficient Kr at normal incidence.
- Oblique incidence theta (at depth h0) via a quasi-periodic Floquet-Bloch cell; scattered-field form:
  u = u_inc + u_s, u_inc = exp(i k0 (x sin theta - y cos theta)).
Outputs per (geometry, theta, alpha): A_cell (whole-cell absorbed fraction of the incident energy flux),
A_piece (absorbed on the real piece / flux incident on its chord), F_flat (padding share), A_flux (1 - Floquet
reflected flux; must equal A_cell).
usage: ..\\.venv\\Scripts\\python.exe solve_depth.py site [site ...] [--theta=-45,-30,...] [--hmin=2]
       [--sigma=10] [--order=4] [--ppw=6] [--tag=name] [--pieces=0,1] [--geoms=MHW,STR_MHW] [--threads=2]
       ..\\.venv\\Scripts\\python.exe solve_depth.py --verify
Writes ../results/real_solver_depth/solve_<site>[_<tag>].csv
"""
import os, sys, json, time, csv
import numpy as np
from scipy import ndimage
from netgen.geom2d import SplineGeometry
from netgen.meshing import MeshingParameters
import ngsolve as ng

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prefractal import reentrant_vertices

PIECES = os.path.join(HERE, "..", "results", "real_solver", "pieces")
DEPTH = os.path.join(HERE, "..", "results", "real_solver", "depth")
OUT = os.path.join(HERE, "..", "results", "real_solver_depth")
GRAV = 9.81
ALPHAS = [0.05, 0.1, 0.2, 0.5]
THETAS = [-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0]
DXV = 2.0          # coefficient grid spacing (m)
PHASE_CONJ = True  # verified (--verify V1): NGSolve's periodic pair needs the conjugate Bloch factor here


# ---------------------------------------------------------------- linear wave theory
def wavenumber(T, h):
    h = np.asarray(h, dtype=float)
    w = 2 * np.pi / T
    y = w * w * h / GRAV
    kh = y / np.tanh(y ** 0.75) ** (2.0 / 3.0)  # Fenton & McKee start
    for _ in range(40):
        t = np.tanh(kh)
        kh = kh - (kh * t - y) / (t + kh * (1 - t * t))
    return kh / h


def ccg(T, h):
    """(c * cg, k) at depth h."""
    k = wavenumber(T, h)
    c = 2 * np.pi / T / k
    kh2 = np.minimum(2 * k * np.asarray(h, dtype=float), 60.0)
    n = 0.5 * (1 + kh2 / np.sinh(kh2))
    return c * c * n, k


# ---------------------------------------------------------------- depth field
class Depth:
    """Smoothed, floored depth on the make_depth grid (piece frame) and its cross-shore profile h_ref(y)."""

    def __init__(self, z, m, level, hmin, sigma, chord):
        self.dx = m["dx"]
        self.xs = m["x0"] + self.dx * np.arange(m["nx"])
        self.ys = m["y0"] + self.dx * np.arange(m["ny"])
        h = np.maximum(level - z.astype(float), hmin)
        if sigma > 0:
            h = np.maximum(ndimage.gaussian_filter(h, sigma / self.dx, mode="nearest"), hmin)
        self.h = h
        cols = (self.xs >= 0) & (self.xs <= chord)
        self.href = np.median(h[:, cols], axis=1)
        self.cols = cols

    def row_median(self, y):
        i = int(np.clip(round((y - self.ys[0]) / self.dx), 0, len(self.ys) - 1))
        return float(np.median(self.h[i, self.cols]))

    def cell(self, e, P, ylo, y_d, y_u, yhi, h0, b, straight=False):
        nX = int(round(P / DXV)) + 1
        Xg = np.linspace(0.0, P, nX)
        nY = int(np.ceil((yhi - ylo) / DXV)) + 1
        Yg = ylo + DXV * np.arange(nY)
        x = Xg - e
        href = np.interp(Yg, self.ys, self.href)
        if straight:
            Hm = np.repeat(href[:, None], nX, axis=1)
        else:
            iy, ix = np.meshgrid((Yg - self.ys[0]) / self.dx, (x - self.xs[0]) / self.dx, indexing="ij")
            H = ndimage.map_coordinates(self.h, [iy, ix], order=1, mode="nearest")
            L = P - 2 * e
            s = np.where(x < 0, -x, np.where(x > L, x - L, 0.0))  # distance beyond the piece ends
            w = 0.5 * (1 + np.cos(np.pi * np.clip(s / b, 0, 1)))
            Hm = w[None, :] * H + (1 - w[None, :]) * href[:, None]
        v = 0.5 * (1 - np.cos(np.pi * np.clip((Yg - y_d) / (y_u - y_d), 0, 1)))
        Hc = (1 - v[:, None]) * Hm + v[:, None] * h0
        return Xg, Yg, Hc, v >= 1.0


# ---------------------------------------------------------------- geometry and mesh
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


def make_mesh(geo, maxh, restrict, hp_levels=2):
    err = None
    for t in range(4):
        try:
            mp = MeshingParameters(maxh=maxh * (0.93 ** t), grading=0.3 - 0.03 * t)
            for (x, y, s) in restrict:
                mp.RestrictH(x=float(x), y=float(y), z=0.0, h=float(s) * (0.93 ** t))
            ngmesh = geo.GenerateMesh(mp=mp)
            mesh = ng.Mesh(ngmesh)
            if hp_levels:
                mesh.RefineHP(hp_levels, 0.15)
            return mesh
        except Exception as e:
            err = e
    raise err


def choose_period(L, k0, sin_t, lam0, pad_min):
    """Smallest-loss period >= L + 2 pad_min that keeps every Floquet order away from grazing."""
    P0 = L + 2 * pad_min
    best, bestP = -1.0, P0
    for P in np.linspace(P0, P0 + lam0, 101):
        m = np.arange(-int(2 * k0 * P / (2 * np.pi)) - 3, int(2 * k0 * P / (2 * np.pi)) + 4)
        kap = k0 * sin_t + 2 * np.pi * m / P
        d = np.min(np.abs(np.abs(kap) - k0)) / (2 * np.pi / P)  # distance from grazing, in units of 2 pi / P
        if d > best + 1e-9:
            best, bestP = d, P
        if best > 0.45:
            break
    return bestP, best


# ---------------------------------------------------------------- one solve set
def solve_cell(q, L, depth, T, lam10, theta_deg, hmin, straight=False, order=4, ppw=6, alphas=ALPHAS,
               n_sample=2048, force_P=None, flat_bottom=None, hp_levels=2, pml_mult=1.0, gap_mult=1.0, keep=None):
    """q: piece in its frame (from (0,0) to (L,0)); depth: Depth or None (with flat_bottom=h for uniform depth).
    Returns a list of dicts, one per alpha."""
    t0 = time.time()
    th = np.radians(theta_deg)
    ymax = float(q[:, 1].max())  # straight reference: same offshore line (h0, lambda0, P) as the real piece
    ylo = float(q[:, 1].min()) if not straight else 0.0
    y_d = ymax + gap_mult * lam10
    if flat_bottom is not None:
        h0 = float(flat_bottom)
    else:
        h0 = depth.row_median(y_d)
    b0, k0 = ccg(T, h0)
    b0, k0 = float(b0), float(k0)
    lam0 = 2 * np.pi / k0
    y_u = y_d + 0.5 * lam0
    ytop = y_u + 0.5 * lam0
    ypml = ytop + pml_mult * lam0
    ys = y_u + 0.25 * lam0
    blend = 0.3 * lam10
    if force_P:
        P, graze = force_P, None
    else:
        P, graze = choose_period(L, k0, np.sin(th), lam0, max(0.3 * lam0, blend + 5.0))
    e = 0.5 * (P - L)
    if straight:
        pts = np.array([[0.0, 0.0], [e, 0.0], [e + L, 0.0], [P, 0.0]])
    else:
        pts = np.vstack([[0.0, 0.0], q + [e, 0.0], [P, 0.0]])
    # coefficients on a node grid covering the whole cell (uniform h0 from y_u up, PML included)
    if flat_bottom is not None:
        Xg = np.linspace(0, P, int(round(P / DXV)) + 1)
        Yg = ylo - 4.0 + DXV * np.arange(int(np.ceil((ypml + 4.0 - ylo + 4.0) / DXV)) + 1)
        Hc = np.full((len(Yg), len(Xg)), h0)
        uni = np.ones(len(Yg), bool)
    else:
        Xg, Yg, Hc, uni = depth.cell(e, P, ylo - 4.0, y_d, y_u, ypml + 4.0, h0, blend, straight=straight)
    bb, kk = ccg(T, Hc)
    beta = bb / b0
    beta[uni, :] = 1.0
    kk[uni, :] = k0
    st, en = (0.0, float(Yg[0])), (P, float(Yg[-1]))
    cf_beta = ng.VoxelCoefficient(st, en, np.ascontiguousarray(beta, dtype=complex), linear=True)
    cf_k = ng.VoxelCoefficient(st, en, np.ascontiguousarray(kk, dtype=complex), linear=True)
    cf_k2b = ng.VoxelCoefficient(st, en, np.ascontiguousarray(kk * kk * beta, dtype=complex), linear=True)
    # mesh: lambda0/ppw offshore, local lambda/ppw where the water is shallower
    maxh = lam0 / ppw
    sloc = 2 * np.pi / kk / ppw
    sub = np.zeros_like(sloc, dtype=bool)
    sub[::2, ::2] = True
    sel = sub & (sloc < 0.9 * maxh)
    YY, XX = np.meshgrid(Yg, Xg, indexing="ij")
    restrict = list(zip(XX[sel], YY[sel], sloc[sel]))
    geo = build(pts, ytop, ypml, hp=(not straight) and hp_levels > 0)
    mesh = make_mesh(geo, maxh, restrict, hp_levels=0 if straight else hp_levels)
    mesh.SetPML(ng.pml.HalfSpace(point=(0, ytop), normal=(0, 1), alpha=3j), "pml")
    # inside the PML the grid lookup would see complex-stretched coordinates: use the exact uniform values
    vol_beta = mesh.MaterialCF({"sea": cf_beta, "pml": 1.0})
    vol_k2b = mesh.MaterialCF({"sea": cf_k2b, "pml": k0 * k0})
    kx = k0 * np.sin(th)
    ph = np.exp(1j * kx * P)
    if PHASE_CONJ:
        ph = np.conj(ph)
    base = ng.H1(mesh, order=order, complex=True)
    try:
        fes = ng.Periodic(base, phase=[ph, ph])
    except Exception:
        fes = ng.Periodic(base, phase=[ph])
    u, v = fes.TnT()
    uinc = ng.exp(1j * k0 * (np.sin(th) * ng.x - np.cos(th) * ng.y))
    grad_uinc = ng.CoefficientFunction((1j * k0 * np.sin(th) * uinc, -1j * k0 * np.cos(th) * uinc))
    nrm = ng.specialcf.normal(2)
    sea = mesh.Materials("sea")
    xs_s = (np.arange(n_sample) + 0.5) * P / n_sample
    mips = mesh(xs_s, np.full(n_sample, ys))
    m_all = np.arange(int(np.floor((-k0 - kx) * P / (2 * np.pi))) - 2, int(np.ceil((k0 - kx) * P / (2 * np.pi))) + 3)
    kap = kx + 2 * np.pi * m_all / P
    prop = np.abs(kap) < k0
    ky = np.sqrt(np.maximum(k0 * k0 - kap * kap, 0.0))
    symmetric = bool(abs(np.sin(th)) < 1e-12)
    out = []
    for alpha in alphas:
        a = ng.BilinearForm(fes, symmetric=symmetric)
        a += vol_beta * ng.grad(u) * ng.grad(v) * ng.dx - vol_k2b * u * v * ng.dx
        a += -1j * alpha * cf_k * cf_beta * u * v * ng.ds("coast|flat")
        f = ng.LinearForm(fes)
        f += (-(cf_beta - 1.0) * grad_uinc * ng.grad(v) + (cf_k2b - k0 * k0) * uinc * v) * ng.dx(definedon=sea)
        f += (1j * alpha * cf_k * cf_beta * uinc - grad_uinc * nrm) * v * ng.ds("coast|flat")
        with ng.TaskManager():
            a.Assemble()
            f.Assemble()
            gfu = ng.GridFunction(fes)
            gfu.vec.data = a.mat.Inverse(fes.FreeDofs(), inverse="sparsecholesky" if symmetric else "umfpack") * f.vec
        utot = gfu + uinc
        dens = alpha * cf_k * cf_beta * ng.Norm(utot) ** 2
        F_coast = ng.Integrate(dens, mesh, ng.BND, definedon=mesh.Boundaries("coast")).real
        F_flat = ng.Integrate(dens, mesh, ng.BND, definedon=mesh.Boundaries("flat")).real
        us = np.asarray(gfu(mips)).ravel()
        cm = np.array([np.mean(us * np.exp(-1j * kp * xs_s)) for kp in kap[prop]])
        refl = float(np.sum(np.abs(cm) ** 2 * ky[prop]) / (k0 * np.cos(th)))
        inc = k0 * np.cos(th)
        out.append(dict(alpha=alpha, A_cell=(F_coast + F_flat) / (inc * P), A_piece=F_coast / (inc * L),
                        F_flat=F_flat / (inc * P), A_flux=1.0 - refl, P=P, h0=h0, lam0=lam0, graze=graze,
                        ndof=fes.ndof, n_prop=int(prop.sum())))
    for o in out:
        o["time"] = (time.time() - t0) / len(out)
    if keep is not None:  # field of the last alpha, for figures
        keep.update(mesh=mesh, gfu=gfu, uinc=uinc, P=P, e=e, pts=pts, ytop=ytop, h0=h0, lam0=lam0,
                    Xg=Xg, Yg=Yg, Hc=Hc)
    return out


# ---------------------------------------------------------------- verification
def ode_straight(hfun, T, h0, theta_deg, alpha, ytop):
    """1-D mild-slope reference for a straight coast: (beta u')' + beta (k^2 - kx^2) u = 0, u'(0) = -i k alpha u(0)."""
    from scipy.integrate import solve_ivp
    b0, k0 = ccg(T, h0)
    kx = k0 * np.sin(np.radians(theta_deg))

    def coef(y):
        b, k = ccg(T, hfun(y))
        return b / b0, k

    beta0, kc = coef(0.0)

    def rhs(y, s):
        b, k = coef(y)
        u, w = s[0] + 1j * s[1], s[2] + 1j * s[3]
        du, dw = w / b, -b * (k * k - kx * kx) * u
        return [du.real, du.imag, dw.real, dw.imag]

    u0, du0 = 1.0 + 0j, -1j * kc * alpha
    w0 = beta0 * du0
    sol = solve_ivp(rhs, (0.0, ytop), [u0.real, u0.imag, w0.real, w0.imag], rtol=1e-10, atol=1e-12, method="DOP853")
    u = sol.y[0, -1] + 1j * sol.y[1, -1]
    du = (sol.y[2, -1] + 1j * sol.y[3, -1]) / coef(ytop)[0]
    ky = np.sqrt(k0 * k0 - kx * kx)
    A = 0.5 * (u - du / (1j * ky))
    B = 0.5 * (u + du / (1j * ky))
    return 1.0 - abs(B / A) ** 2


class ProfileDepth(Depth):
    """A laterally uniform analytic profile on a Depth-like grid, for the verification runs."""

    def __init__(self, hfun, L, ylo, yhi):
        self.dx = 1.0
        self.xs = np.arange(-200.0, L + 200.0, 1.0)
        self.ys = np.arange(ylo, yhi, 1.0)
        prof = np.array([hfun(y) for y in self.ys])
        self.h = np.repeat(prof[:, None], len(self.xs), axis=1)
        self.cols = (self.xs >= 0) & (self.xs <= L)
        self.href = prof


def verify():
    global PHASE_CONJ
    T, L = 10.0, 300.0
    q = np.array([[0.0, 0.0], [L, 0.0]])
    print("V1 flat bottom (h = 10 m), straight coast, oblique: exact A = 4 a cos t / (cos t + a)^2")
    for conj in (False, True):
        PHASE_CONJ = conj
        r = solve_cell(q, L, None, T, 100.0, 30.0, 2.0, straight=True, alphas=[0.2], flat_bottom=10.0)[0]
        ex = 4 * 0.2 * np.cos(np.radians(30)) / (np.cos(np.radians(30)) + 0.2) ** 2
        print(f"  phase {'conj' if conj else 'plain'}: A_cell={r['A_cell']:.6f} A_flux={r['A_flux']:.6f} exact={ex:.6f}")
        if abs(r["A_cell"] - ex) < 1e-3 and abs(r["A_flux"] - ex) < 1e-3:
            break
    print(f"  -> PHASE_CONJ = {PHASE_CONJ}")
    for th in (0.0, 20.0, 45.0):
        for al in (0.05, 0.5):
            r = solve_cell(q, L, None, T, 100.0, th, 2.0, straight=True, alphas=[al], flat_bottom=10.0)[0]
            ex = 4 * al * np.cos(np.radians(th)) / (np.cos(np.radians(th)) + al) ** 2
            print(f"  theta={th:4.0f} alpha={al:.2f}: A_cell={r['A_cell']:.6f} A_flux={r['A_flux']:.6f} exact={ex:.6f} "
                  f"err={abs(r['A_cell'] - ex):.1e} ndof={r['ndof']}")
    print("V2 sloping bottom (2 -> 14 m over 150 m), straight coast, against a 1-D ODE solution")
    hfun = lambda y: 2.0 + 12.0 * 0.5 * (1 - np.cos(np.pi * np.clip(y / 150.0, 0, 1)))
    dep = ProfileDepth(hfun, L, -20.0, 900.0)
    for th in (0.0, 30.0):
        for al in (0.05, 0.2):
            r = solve_cell(q, L, dep, T, 160.0, th, 2.0, straight=True, alphas=[al])[0]
            ex = ode_straight(hfun, T, r["h0"], th, al, 400.0)
            print(f"  theta={th:4.0f} alpha={al:.2f}: A_cell={r['A_cell']:.6f} A_flux={r['A_flux']:.6f} ODE={ex:.6f} "
                  f"err={abs(r['A_cell'] - ex):.1e} h0={r['h0']:.2f} ndof={r['ndof']}")
    return PHASE_CONJ


# ---------------------------------------------------------------- driver
def load_site(site):
    meta = json.load(open(os.path.join(PIECES, "pieces.json")))[site]
    dmeta = json.load(open(os.path.join(DEPTH, "depth.json")))[site]
    arr = np.load(os.path.join(PIECES, f"{site}.npz"))
    darr = np.load(os.path.join(DEPTH, f"{site}.npz"))
    return meta, dmeta, arr, darr


def main():
    global PHASE_CONJ
    opt = {a.split("=")[0][2:]: a.split("=")[1] for a in sys.argv[1:] if a.startswith("--") and "=" in a}
    if "piecesdir" in opt:  # alternative stretch set (e.g. a different simplification ruler)
        global PIECES
        PIECES = os.path.join(HERE, "..", "results", "real_solver", opt["piecesdir"])
    if "--verify" in sys.argv:
        verify()
        return
    sites = [a for a in sys.argv[1:] if not a.startswith("--")]
    thetas = [float(t) for t in opt["theta"].split(",")] if "theta" in opt else THETAS
    hmin, sigma = float(opt.get("hmin", 2.0)), float(opt.get("sigma", 10.0))
    order, ppw = int(opt.get("order", 4)), float(opt.get("ppw", 6))
    tag = opt.get("tag", "")
    want_p = [int(p) for p in opt["pieces"].split(",")] if "pieces" in opt else None
    geoms = opt.get("geoms", "MHW,MHW+1,STR_MHW,STR_MHW+1,MHWsmooth").split(",")
    smooth_thetas = [float(t) for t in opt.get("smooththeta", "0").split(",")]
    alphas = [float(a) for a in opt["alphas"].split(",")] if "alphas" in opt else ALPHAS
    ng.SetNumThreads(int(opt.get("threads", 2)))
    T_of = {r["site"]: float(r["Tp_median"]) for r in csv.DictReader(open(os.path.join(HERE, "..", "results", "wave_climate.csv")))}
    os.makedirs(OUT, exist_ok=True)
    for site in sites:
        meta, dmeta, arr, darr = load_site(site)
        T, lam10 = T_of[site], meta["wavelength"]
        dinfo = {(d["piece"], d["level"]): d for d in dmeta["pieces"]}
        name = os.path.join(OUT, f"solve_{site}{'_' + tag if tag else ''}.csv")
        # resume: keep finished (piece, geometry, angle) results from an earlier, interrupted run
        rows = list(csv.DictReader(open(name))) if os.path.exists(name) else []
        done = {(int(r["piece"]), r["geom"], float(r["theta"])) for r in rows}
        for k in range(meta["n_pieces"]):
            if want_p is not None and k not in want_p:
                continue
            deps = {}
            for lev in ("MHW", "MHW+1"):
                d = dinfo[(k, lev)]
                deps[lev] = Depth(darr[f"p{k}_{lev}_z"], d, d["level_z"], hmin, sigma, d["chord"])
            for g in geoms:
                lev = "MHW+1" if g.endswith("MHW+1") else "MHW"
                key = f"p{k}_{'MHWsmooth' if g == 'MHWsmooth' else lev}"
                pts = arr[key]
                info = next(i for i in meta["pieces"] if i["piece"] == k and i["level"] == ("MHWsmooth" if g == "MHWsmooth" else lev))
                q = pts[1:-1] - [info["pad"], 0.0]
                L = info["chord"]
                straight = g.startswith("STR_")
                for th in (smooth_thetas if g == "MHWsmooth" else thetas):
                    if (k, g, th) in done:
                        continue
                    res = solve_cell(q, L, deps[lev], T, lam10, th, hmin, straight=straight, order=order, ppw=ppw,
                                     gap_mult=float(opt.get("gap", 1.0)), alphas=alphas)
                    for r in res:
                        rows.append(dict(site=site, piece=k, geom=g, theta=th, chord=L, G_arc=info["G_arc"], T=T,
                                         hmin=hmin, sigma=sigma, order=order, ppw=ppw,
                                         normal_bearing=dinfo[(k, lev)]["normal_bearing"], **r))
                    r2 = next((r for r in res if r["alpha"] == 0.2), res[0])
                    print(f"{site:16s} p{k} {g:10s} th={th:+5.0f} h0={r2['h0']:5.1f} P={r2['P']:6.0f} ndof={r2['ndof']:7d} "
                          f"A(0.2)={r2['A_cell']:.4f} piece={r2['A_piece']:.4f} bal={abs(r2['A_cell'] - r2['A_flux']):.1e} "
                          f"t={r2['time'] * len(res):.0f}s", flush=True)
                    with open(name, "w", newline="") as fh:
                        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                        w.writeheader()
                        w.writerows(rows)


if __name__ == "__main__":
    main()
