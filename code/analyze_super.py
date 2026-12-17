"""Super-wavelength sweep: where is the absorption peak, and does the law predict it?

For each (kL, alpha): A(D) from hp-FEM, peak location D_peak (cubic spline),
and the law A = 4 x/(1+x)^2 with x = alpha * G_q,  G_q = (c/(k ell))^(D-1),
L_q = c/k fitted once for all runs (least squares on A).
"""
import os, csv
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar, brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prefractal import koch_stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def load(name):
    with open(os.path.join(RES, f"sweep_{name}.csv")) as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for key in rows[0]:
        try:
            out[key] = np.array([float(r[key]) for r in rows])
        except ValueError:
            out[key] = np.array([r[key] for r in rows])
    return out


def law(x):
    return 4 * x / (1 + x) ** 2


def Gq(D, n, kL, c, L=1.0):
    st = koch_stats(D, n, L)
    Lq = min(c / kL, L)  # quasi-static zone cannot exceed the outer cutoff
    if D <= 1.0:
        return 1.0
    # perimeter gain of the part of the coast below scale Lq
    return max(Lq / st["ell"], 1.0) ** (D - 1.0)


def main(name="super"):
    d = load(name)
    n = int(d["n"][0])
    print(f"energy balance: max |A_surf - A_flux| = {np.abs(d['A_surf'] - d['A_flux']).max():.1e}")

    def cost(logc):
        c = np.exp(logc)
        pred = np.array([law(a * Gq(D, n, k, c)) for D, k, a in zip(d["D"], d["kL"], d["alpha"])])
        return np.mean((pred - d["A_surf"]) ** 2)

    r = minimize_scalar(cost, bounds=(np.log(0.05), np.log(20)), method="bounded")
    c = float(np.exp(r.x))
    pred = np.array([law(a * Gq(D, n, k, c)) for D, k, a in zip(d["D"], d["kL"], d["alpha"])])
    err = np.abs(pred - d["A_surf"])
    print(f"fitted c = {c:.3f}  (L_q = c/k);  rms error {np.sqrt(r.fun):.4f}, max {err.max():.4f}")

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    Dg = np.linspace(1.0, 1.55, 300)
    cols = plt.cm.viridis(np.linspace(0, 0.9, 4))
    print(f"{'kL':>5} {'alpha':>6} {'D_peak(FEM)':>12} {'A_max(FEM)':>11} {'D*(law)':>8} {'A(D=1)':>8}")
    for ax, kL in zip(axs, sorted(set(d["kL"]))):
        for col, a in zip(cols, sorted(set(d["alpha"]))):
            m = (d["kL"] == kL) & (d["alpha"] == a)
            Ds, As = d["D"][m], d["A_surf"][m]
            o = np.argsort(Ds)
            Ds, As = Ds[o], As[o]
            cs = CubicSpline(Ds, As)
            fine = np.linspace(Ds[0], Ds[-1], 2000)
            i = np.argmax(cs(fine))
            Dpk, Amax = fine[i], cs(fine[i])
            f = lambda D: a * Gq(D, n, kL, c) - 1.0
            try:
                Dst = brentq(f, 1.0 + 1e-9, 1.55) if f(1.55) > 0 else np.nan
            except ValueError:
                Dst = np.nan
            print(f"{kL:5.0f} {a:6.2f} {Dpk:12.3f} {Amax:11.4f} {Dst:8.3f} {As[0]:8.4f}")
            ax.plot(Ds, As, "o", color=col, ms=4, label=f"α = {a:g}")
            ax.plot(Dg, [law(a * Gq(D, n, kL, c)) for D in Dg], "-", color=col, lw=1)
        ax.set_title(f"kL = {kL:g}  (λ/L = {2 * np.pi / kL:.2f})")
        ax.set_xlabel("D")
    axs[0].set_ylabel("absorbed fraction A")
    axs[0].legend(fontsize=8)
    fig.suptitle(f"Super-wavelength coasts (Koch bays, n = {n}): hp-FEM (dots) vs law with L_q = {c:.2f}/k (lines)")
    fig.tight_layout()
    out = os.path.join(RES, f"fig_{name}_draft.png")
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
