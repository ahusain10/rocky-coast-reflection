"""Figure 1 of the paper, in the house style of Figs. 2-4 (.venv: needs NGSolve for panel a and e).

a: wave amplitude in front of Koch coasts D = 1.10, 4/3, 1.50 (kL = 15, alpha = 0.2, n = 5).
b: absorbed fraction against D (kL = 0.3, n = 5, bays), hp-FEM dots and Eq. 1 lines, five alpha.
c: all 720 Koch runs and 160 random-coast runs against x = alpha G, with 4x/(1+x)^2.
d: deviation from the law against the screening parameter k alpha L_p.
e: p-convergence on a Koch coast (D = 4/3, n = 4, kL = 0.3, alpha = 0.2).
Fields and convergence are cached in ../results/fig1_cache.npz and ../results/convergence_koch.csv.
usage: ..\\.venv\\Scripts\\python.exe fig1_paper.py  ->  ../manuscript/figures/fig1.png
"""
import os, sys, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prefractal import koch_coast, koch_stats

RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "manuscript", "figures")
INK, INK2, GRID, LAND = "#191919", "#666666", "#e5e5e5", "#d6d6d6"
ALPHA_COL = {0.05: "#0e3d7e", 0.1: "#1757ac", 0.2: "#2370cd", 0.35: "#519ced", 0.5: "#9dc8f7"}
CAT = ["#257de0", "#f47230", "#00b894"]
CMAP = LinearSegmentedColormap.from_list("blue_seq", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
                                                     "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})


def fields():
    cache = os.path.join(RES, "fig1_cache.npz")
    if os.path.exists(cache):
        return dict(np.load(cache))
    from helmholtz_coast import solve_coast
    out = {}
    NX = 520
    ylo, yhi = -0.42, 0.6
    xs = np.linspace(0.0005, 0.9995, NX)
    ys = np.linspace(ylo, yhi, int(NX * (yhi - ylo)))
    X, Y = np.meshgrid(xs, ys)
    for i, D in enumerate((1.1, 4 / 3, 1.5)):
        pts = koch_coast(D, 5)
        res, (mesh, gfu, uinc) = solve_coast(pts, 15.0, 0.2, order=5, ppw=6, hp_levels=4)
        poly = np.vstack([pts, [[1.0, yhi + 1], [0.0, yhi + 1]]])
        inside = Path(poly).contains_points(np.c_[X.ravel(), Y.ravel()])
        Z = np.full(X.size, np.nan)
        Z[inside] = np.abs((gfu + uinc)(mesh(X.ravel()[inside], Y.ravel()[inside]))).ravel()
        out[f"Z{i}"] = Z.reshape(X.shape)
        out[f"pts{i}"] = pts
        out[f"A{i}"] = res["A_surf"]
        print(f"D={D:.3f}: A={res['A_surf']:.4f}", flush=True)
    out["ext"] = np.array([0, 1, ylo, yhi])
    np.savez_compressed(cache, **out)
    return out


def convergence():
    f = os.path.join(RES, "convergence_koch.csv")
    if not os.path.exists(f):
        from helmholtz_coast import solve_coast
        pts = koch_coast(4 / 3, 4)
        rows = []
        for p in (2, 3, 4, 5, 6, 7):
            res, _ = solve_coast(pts, 0.3, 0.2, order=p, hp_levels=4)
            rows.append(dict(p=p, ndof=res["ndof"], A_surf=res["A_surf"], A_flux=res["A_flux"]))
            print(f"p={p} ndof={res['ndof']} A={res['A_surf']:.12f}", flush=True)
        with open(f, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    rows = list(csv.DictReader(open(f)))
    return np.array([int(r["p"]) for r in rows]), np.array([int(r["ndof"]) for r in rows]), \
        np.array([float(r["A_surf"]) for r in rows]), np.array([float(r["A_flux"]) for r in rows])


def load(name):
    rows = list(csv.DictReader(open(os.path.join(RES, f"sweep_{name}.csv"))))
    out = {}
    for k in rows[0]:
        try:
            out[k] = np.array([float(r[k]) for r in rows])
        except ValueError:
            out[k] = np.array([r[k] for r in rows])
    return out


def law(x):
    return 4 * x / (1 + x) ** 2


def main():
    F = fields()
    p, ndof, A, Af = convergence()
    sub, rnd = load("sub"), load("rand")
    fig = plt.figure(figsize=(7.2, 5.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.05])
    # a: three fields
    ga = gs[0, :].subgridspec(1, 3)
    for i, D in enumerate((1.1, 4 / 3, 1.5)):
        ax = fig.add_subplot(ga[0, i])
        e = F["ext"]
        im = ax.imshow(F[f"Z{i}"], origin="lower", extent=tuple(e), cmap=CMAP, vmin=0, vmax=2, interpolation="bilinear")
        pts = F[f"pts{i}"]
        ax.fill(np.r_[pts[:, 0], 1, 0], np.r_[pts[:, 1], e[2] - 0.1, e[2] - 0.1], color=LAND, lw=0)
        ax.plot(pts[:, 0], pts[:, 1], color=INK, lw=0.4)
        ax.set_xlim(0, 1)
        ax.set_ylim(e[2], e[3])
        ax.set_aspect("equal")
        ax.set_xticks([0, 0.5, 1])
        ax.set_title(("a   " if i == 0 else "") + f"D = {D:.2f}, absorbed {float(F[f'A{i}']):.2f}", fontsize=7)
        ax.set_xlabel("x / L")
        if i == 0:
            ax.set_ylabel("y / L")
        else:
            ax.set_yticklabels([])
    cb = fig.colorbar(im, ax=fig.axes[:3], shrink=0.85, pad=0.01)
    cb.set_label("|η| / incident amplitude")
    # b: A vs D
    b = fig.add_subplot(gs[1, 0])
    m0 = (sub["kL"] == 0.3) & (sub["n"] == 5) & (sub["orient"] == "land")
    Dg = np.linspace(1.0, 1.56, 200)
    Gg = np.array([koch_stats(D, 5)["G"] for D in Dg])
    for a in sorted(set(sub["alpha"])):
        m = m0 & (sub["alpha"] == a)
        b.plot(Dg, law(a * Gg), color=ALPHA_COL[a], lw=1)
        b.plot(sub["D"][m], sub["A_surf"][m], "o", color=ALPHA_COL[a], ms=3.2, mec="white", mew=0.4, label=f"α = {a:g}")
    b.set_xlabel("fractal dimension D")
    b.set_ylabel("absorbed fraction")
    b.set_ylim(0, 1.04)
    b.grid(color=GRID, lw=0.5)
    b.legend(fontsize=5.5, loc="lower right", handletextpad=0.2)
    b.set_title("b   Optimum dimension")
    # c: collapse
    c = fig.add_subplot(gs[1, 1])
    for a in sorted(set(sub["alpha"])):
        m = sub["alpha"] == a
        c.plot(sub["alpha"][m] * sub["G"][m], sub["A_surf"][m], "o", color=ALPHA_COL[a], ms=2.2, alpha=0.8, mew=0)
    c.plot(rnd["alpha"] * rnd["G"], rnd["A_surf"], "x", color=INK, ms=2.5, mew=0.5, label="random coasts")
    xx = np.logspace(-2, 1.5, 300)
    c.plot(xx, law(xx), "-", color=INK2, lw=0.8, label="4x/(1+x)²")
    c.set_xscale("log")
    c.set_xlabel("x = αG")
    c.set_ylabel("absorbed fraction")
    c.grid(color=GRID, lw=0.5)
    c.legend(fontsize=5.5, loc="center left")
    c.set_title("c   Collapse (880 runs)")
    # d: deviation vs screening
    d = fig.add_subplot(gs[1, 2])
    err = sub["A_surf"] - sub["A_theory"]
    for (kL, mk), col in zip(((0.1, "o"), (0.3, "s"), (1.0, "^")), CAT):
        m = sub["kL"] == kL
        d.plot(sub["kaLp"][m], err[m], mk, color=col, ms=2.4, mew=0, alpha=0.85, label=f"kL = {kL:g}")
    d.axhline(0, color=INK2, lw=0.6)
    d.set_xscale("log")
    d.set_xlabel("screening kαL$_p$")
    d.set_ylabel("absorbed − Eq. 1")
    d.grid(color=GRID, lw=0.5)
    d.legend(fontsize=5.5, loc="upper left", handletextpad=0.2)
    d.set_title("d   Deviations")
    # e: convergence
    e = fig.add_subplot(gs[1, 3])
    ref = A[-1]
    e.semilogy(p[:-1], np.abs(A[:-1] - ref), "o-", color=CAT[0], ms=3.5, lw=1, label="|A − A(p=7)|")
    e.semilogy(p, np.maximum(np.abs(A - Af), 1e-16), "s--", color=CAT[1], ms=3, lw=0.8, label="energy balance")
    e.set_xlabel("polynomial order p")
    e.set_ylabel("error")
    e.grid(color=GRID, lw=0.5)
    e.legend(fontsize=5.5, loc="upper right")
    e.set_title("e   hp convergence")
    os.makedirs(FIG, exist_ok=True)
    out = os.path.join(FIG, "fig1.png")
    fig.savefig(out, dpi=300)
    print("saved", out)
    print("convergence:", [f"p={a}: {abs(x - ref):.1e}" for a, x in zip(p[:-1], A[:-1])], "balance max", np.max(np.abs(A - Af)))


if __name__ == "__main__":
    main()
