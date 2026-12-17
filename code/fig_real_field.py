"""Wave-amplitude map on a real rocky coastline and on the straight reference coast (.venv).

usage: ..\\.venv\\Scripts\\python.exe fig_real_field.py [site] [piece] [theta] [alpha]
Defaults: monterey_pg 0 0 0.1. Writes ../results/real_solver_depth/field_<site>_p<piece>.png and .npz.
"""
import os, sys, csv, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import solve_depth as sd
import ngsolve as ng

OUT = os.path.join(HERE, "..", "results", "real_solver_depth")
BLUE = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CMAP = LinearSegmentedColormap.from_list("blue_seq", BLUE)
LAND, INK, INK2 = "#d6d6d6", "#191919", "#666666"


def field(q, L, dep, T, lam10, th, a, straight):
    keep = {}
    r = sd.solve_cell(q, L, dep, T, lam10, th, 2.0, straight=straight, alphas=[a], keep=keep)[0]
    pts, P, e = keep["pts"], keep["P"], keep["e"]
    x0, x1 = e - 60.0, e + L + 60.0
    y0 = min(-10.0, float(pts[:, 1].min()) - 10.0)
    y1 = float(q[:, 1].max()) + 1.0 * lam10
    nx = 900
    ny = int(nx * (y1 - y0) / (x1 - x0))
    X, Y = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny))
    poly = np.vstack([pts, [[P, keep["ytop"]], [0.0, keep["ytop"]]]])
    inside = Path(poly).contains_points(np.c_[X.ravel(), Y.ravel()]).reshape(X.shape)
    U = np.full(X.shape, np.nan)
    m = inside.ravel()
    mp = keep["mesh"](X.ravel()[m], Y.ravel()[m])
    vals = np.asarray((keep["gfu"] + keep["uinc"])(mp)).ravel()
    U.ravel()[np.flatnonzero(m)] = np.abs(vals)
    # seabed depth on the same grid (from the solver's coefficient grid)
    from scipy.interpolate import RegularGridInterpolator
    H = RegularGridInterpolator((keep["Yg"], keep["Xg"]), keep["Hc"], bounds_error=False, fill_value=np.nan)((Y, X))
    H[~inside] = np.nan
    return dict(X=X - e, Y=Y, U=U, H=H, coast=pts - [e, 0.0], r=r)


def main():
    a = sys.argv[1:]
    site = a[0] if a else "monterey_pg"
    k = int(a[1]) if len(a) > 1 else 0
    th = float(a[2]) if len(a) > 2 else 0.0
    alpha = float(a[3]) if len(a) > 3 else 0.1
    ng.SetNumThreads(4)
    meta, dmeta, arr, darr = sd.load_site(site)
    T = {r["site"]: float(r["Tp_median"]) for r in csv.DictReader(open(os.path.join(HERE, "..", "results", "wave_climate.csv")))}[site]
    lam10 = meta["wavelength"]
    d = next(x for x in dmeta["pieces"] if x["piece"] == k and x["level"] == "MHW")
    info = next(i for i in meta["pieces"] if i["piece"] == k and i["level"] == "MHW")
    q = arr[f"p{k}_MHW"][1:-1] - [info["pad"], 0.0]
    L = info["chord"]
    dep = sd.Depth(darr[f"p{k}_MHW_z"], d, d["level_z"], 2.0, 10.0, L)
    F = {s: field(q, L, dep, T, lam10, th, alpha, s) for s in (False, True)}
    vmax = np.nanpercentile(np.r_[F[False]["U"].ravel(), F[True]["U"].ravel()], 99)
    np.savez_compressed(os.path.join(OUT, f"field_{site}_p{k}.npz"),
                        **{f"{'str' if s else 'real'}_{n}": F[s][n] for s in F for n in ("X", "Y", "U", "H", "coast")})
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 6.4), sharex=True, constrained_layout=True)
    for i, s in enumerate((False, True)):
        f = F[s]
        ax[i].set_facecolor(LAND)
        im = ax[i].pcolormesh(f["X"], f["Y"], f["U"], cmap=CMAP, vmin=0, vmax=vmax, shading="auto", rasterized=True)
        cs = ax[i].contour(f["X"], f["Y"], f["H"], levels=[5, 10, 20], colors=INK2, linewidths=0.5)
        ax[i].clabel(cs, fmt="%d m", fontsize=6, inline=True)
        ax[i].plot(f["coast"][:, 0], f["coast"][:, 1], color=INK, lw=0.7)
        ax[i].set_aspect("equal")
        lab = "real coastline (MHW, lidar)" if not s else "straight coast, same seabed profile"
        ax[i].set_title(f"{'b' if s else 'a'}   {lab}:  absorbed {f['r']['A_cell']:.2f} of the incident energy",
                        loc="left", fontsize=8, color=INK)
        ax[i].set_ylabel("distance offshore (m)", fontsize=8, color=INK2)
        ax[i].tick_params(labelsize=7, colors=INK2)
    ax[1].set_xlabel("distance along the coast (m)", fontsize=8, color=INK2)
    cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.01)
    cb.set_label("wave amplitude / incident amplitude", fontsize=8, color=INK2)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    fig.suptitle(f"{site.replace('_', ' ')}, T = {T:.1f} s, θ = {th:g}°, α = {alpha:g} (h0 = {F[False]['r']['h0']:.1f} m)",
                 fontsize=8, color=INK2)
    out = os.path.join(OUT, f"field_{site}_p{k}.png")
    fig.savefig(out, dpi=200)
    print("saved", out, " A_real", F[False]["r"]["A_cell"], " A_straight", F[True]["r"]["A_cell"])


if __name__ == "__main__":
    main()
