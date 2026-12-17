"""Analysis + draft Figure 1 for the sub-wavelength sweep."""
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


def summary(d, label):
    err = np.abs(d["A_surf"] - d["A_theory"])
    bal = np.abs(d["A_surf"] - d["A_flux"])
    print(f"--- {label}: {len(err)} runs")
    print(f"energy balance |A_surf - A_flux|: max {bal.max():.1e}, median {np.median(bal):.1e}")
    print(f"|A - law|: max {err.max():.4f}, median {np.median(err):.4f}, 95th pct {np.percentile(err, 95):.4f}")
    if "kaLp" in d:
        for lo, hi in ((0, 0.1), (0.1, 0.3), (0.3, 1), (1, 3), (3, 100)):
            m = (d["kaLp"] >= lo) & (d["kaLp"] < hi)
            if m.any():
                print(f"  screening k*alpha*Lp in [{lo},{hi}): n={m.sum():3d} "
                      f"max|A-law|={err[m].max():.4f} median={np.median(err[m]):.4f}")


def main():
    sub = load("sub")
    summary(sub, "Koch, sub-wavelength (all)")
    for kL in (0.1, 0.3, 1.0):
        m = sub["kL"] == kL
        summary({k: v[m] for k, v in sub.items()}, f"Koch, kL={kL}")
    have_rand = os.path.exists(os.path.join(RES, "sweep_rand.csv"))
    if have_rand:
        rnd = load("rand")
        summary(rnd, "random midpoint-displacement coasts, kL=0.3")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    # (a) A vs D at kL = 0.3, n = 5, bays
    m0 = (sub["kL"] == 0.3) & (sub["n"] == 5) & (sub["orient"] == "land")
    cols = plt.cm.viridis(np.linspace(0, 0.9, 5))
    Dg = np.linspace(1.0, 1.56, 200)
    from prefractal import koch_stats
    Gg = np.array([koch_stats(D, 5)["G"] for D in Dg])
    for c, a in zip(cols, sorted(set(sub["alpha"]))):
        m = m0 & (sub["alpha"] == a)
        ax[0].plot(Dg, law(a * Gg), color=c, lw=1.5)
        ax[0].plot(sub["D"][m], sub["A_surf"][m], "o", color=c, ms=5, label=f"α = {a:g}")
        Dstar = 1 + np.log(1 / a) / np.log(1 / koch_stats(4 / 3, 5)["r"] ** 5)  # approx (D-dependent ell)
    ax[0].set_xlabel("fractal dimension D")
    ax[0].set_ylabel("absorbed fraction A")
    ax[0].set_title("(a) Koch bays, n = 5, kL = 0.3: hp-FEM (dots) vs law (lines)")
    ax[0].legend(fontsize=8)
    # (b) collapse onto 4x/(1+x)^2
    x = sub["alpha"] * sub["G"]
    sc = ax[1].scatter(x, sub["A_surf"], c=np.log10(sub["kaLp"]), s=10, cmap="plasma")
    if have_rand:
        ax[1].scatter(rnd["alpha"] * rnd["G"], rnd["A_surf"], marker="x", c="k", s=18,
                      label="random coasts")
        ax[1].legend(fontsize=8)
    xx = np.logspace(-2, 1.5, 300)
    ax[1].plot(xx, law(xx), "k-", lw=1)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("α G  (G = perimeter gain)")
    ax[1].set_ylabel("A")
    ax[1].set_title("(b) all runs collapse on 4αG/(1+αG)²")
    plt.colorbar(sc, ax=ax[1], label="log10(k α L_p)  (screening)")
    # (c) deviation vs screening parameter
    err = sub["A_surf"] - sub["A_theory"]
    for kL, mk in ((0.1, "o"), (0.3, "s"), (1.0, "^")):
        m = sub["kL"] == kL
        ax[2].scatter(sub["kaLp"][m], err[m], s=10, marker=mk, label=f"kL = {kL}")
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].set_xscale("log")
    ax[2].set_xlabel("screening parameter k α L_p")
    ax[2].set_ylabel("A − law")
    ax[2].set_title("(c) deviations grow with screening and kL")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(RES, "fig1_draft.png")
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
