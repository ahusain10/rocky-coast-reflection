"""Global estimate: wave power reflected by the world's rocky coasts, smooth vs real geometry (system Python).

Ingredients (all documented in the paper):
- rock admittance alpha calibrated at Hopkins Marine Station (validation.json; R^2 = 0.08, range 0.06-0.10);
- reflection of real coastline stretches at that alpha: the mild-slope solver for the 77 US stretches at
  alpha = 0.3 (run tag a03), and the length law R = ((1 - alpha G)/(1 + alpha G))^2 with G = length/chord for
  every measured stretch (123 US, plus Norway), after checking the law against the solver at alpha = 0.3;
- smooth (straight) coast of the same rock: R0 = ((1 - alpha)/(1 + alpha))^2;
- global coastal wave power P = 2.11 +- 0.05 TW (Gunn & Stock-Williams 2012; flux across a line 30 nmi
  offshore, an upper bound for the power reaching the shore) and the cliffed share of the world's shoreline
  f = 0.52 (Young & Carilli 2019), assumed to receive a proportional share of the power.
Monte Carlo over alpha (calibration range), the stretch geometry (bootstrap) and f (0.40-0.60).
usage: python -P -E global_estimate.py  ->  ../results/global/global_estimate.json, fig
"""
import os, csv, json, glob
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
RD = os.path.join(RES, "real_solver_depth")
OUT = os.path.join(RES, "global")
P_COAST, P_SD = 2.11, 0.05 / 1.96      # TW (95% CI +-0.05)
F_ROCKY = 0.52
THETAS = [-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0]


def law_R(alpha, G):
    x = alpha * np.asarray(G)
    return ((1 - x) / (1 + x)) ** 2


def fem_a03():
    """Per-stretch reflection from the alpha = 0.3 runs (normal incidence and cos-weighted spread)."""
    R = {}
    for f in glob.glob(os.path.join(RD, "solve_*_a03.csv")):
        for r in csv.DictReader(open(f)):
            R[(r["site"], int(r["piece"]), r["geom"], float(r["theta"]))] = r
    meta = json.load(open(os.path.join(RES, "real_solver", "pieces", "pieces.json")))
    out = []
    for (s, p, g, th) in R:
        if g != "MHW" or th != 0.0:
            continue
        An, As = [], []
        for t in THETAS:
            rr, st = R[(s, p, "MHW", t)], R[(s, p, "STR_MHW", t)]
            P, L = float(rr["P"]), float(rr["chord"])
            An.append((float(rr["A_cell"]) * P - float(st["A_cell"]) * (P - L)) / L)
            As.append(float(st["A_cell"]))
        cw = np.cos(np.radians(THETAS))
        G = next(i["G_arc"] for i in meta[s]["pieces"] if i["piece"] == p and i["level"] == "MHW")
        out.append(dict(site=s, piece=p, G=G, R_normal=1 - An[3], R_spread=1 - (cw * An).sum() / cw.sum(),
                        Rs_normal=1 - As[3], Rs_spread=1 - (cw * np.array(As)).sum() / cw.sum()))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    val = json.load(open(os.path.join(RD, "validation.json")))
    a_cal = val["spread"]["alpha"] if np.isfinite(val["spread"]["alpha"]) else val["normal"]["alpha"]
    a_lo, a_hi = sorted(val["spread"]["alpha_range"])
    fem = fem_a03()
    G_fem = np.array([r["G"] for r in fem])
    Rf = np.array([r["R_spread"] for r in fem])
    Rs = np.array([r["Rs_spread"] for r in fem])
    Rl = law_R(0.3, G_fem)
    print(f"alpha = 0.3, {len(fem)} US stretches: solver R2 median {np.median(Rf):.3f} (IQR {np.percentile(Rf, 25):.3f}-{np.percentile(Rf, 75):.3f}), "
          f"mean {Rf.mean():.3f}; straight {np.median(Rs):.3f}; length law median {np.median(Rl):.3f}; "
          f"law - solver median {np.median(Rl - Rf):+.3f}, |diff| median {np.median(np.abs(Rl - Rf)):.3f}; Spearman {stats.spearmanr(Rl, Rf)[0]:.2f}")
    regions = {}
    for f in ("us", "norway"):
        p = os.path.join(RES, "length_ratio", f"{f}.csv")
        if os.path.exists(p):
            for r in csv.DictReader(open(p)):
                regions.setdefault(r["region"], []).append(float(r["G"]))
    res = dict(alpha_cal=a_cal, alpha_range=[a_lo, a_hi], fem_alpha03=dict(n=len(fem), R_median=float(np.median(Rf)), R_mean=float(Rf.mean()),
               R_straight=float(np.median(Rs)), law_minus_fem_median=float(np.median(Rl - Rf))), regions={})
    for reg, G in regions.items():
        G = np.array(G)
        R = law_R(a_cal, G)
        res["regions"][reg] = dict(n=len(G), G_median=float(np.median(G)), G_iqr=[float(np.percentile(G, 25)), float(np.percentile(G, 75))],
                                   R_median=float(np.median(R)), R_mean=float(R.mean()))
        print(f"{reg:10s} n={len(G):3d}  G median {np.median(G):.2f} (IQR {np.percentile(G, 25):.2f}-{np.percentile(G, 75):.2f})  "
              f"law R2 at alpha {a_cal:.2f}: median {np.median(R):.3f}, mean {R.mean():.3f}")
    G_all = np.concatenate([np.array(v) for v in regions.values()])
    # bias of the law against the solver at alpha 0.3 (spread): add back the median solver - law offset
    bias = float(np.median(Rf - Rl))
    rng = np.random.default_rng(1)
    N = 20000
    a = np.exp(rng.uniform(np.log(a_lo), np.log(a_hi), N))
    f = rng.uniform(0.40, 0.60, N)
    P = rng.normal(P_COAST, P_SD, N)
    Rreal = np.empty(N)
    for k in range(N):
        Gs = rng.choice(G_all, size=len(G_all), replace=True)
        Rreal[k] = np.clip(law_R(a[k], Gs) + bias, 0, 1).mean()
    R0 = ((1 - a) / (1 + a)) ** 2
    Pr, Ps = f * P * Rreal, f * P * R0
    q = lambda v: [float(np.percentile(v, 5)), float(np.median(v)), float(np.percentile(v, 95))]
    res["global"] = dict(R_real=q(Rreal), R_smooth=q(R0), P_reflected_real_TW=q(Pr), P_reflected_smooth_TW=q(Ps),
                         P_extra_absorbed_TW=q(Ps - Pr), share_of_global_coastal_power=q((Ps - Pr) / P), law_bias=bias)
    print(f"\nGlobal (5-50-95%): rocky-coast reflected energy fraction real {q(Rreal)}, smooth {q(R0)}")
    print(f"reflected power, real geometry {q(Pr)} TW; smooth coastline {q(Ps)} TW; difference {q(Ps - Pr)} TW "
          f"= {q(100 * (Ps - Pr) / P)} % of global coastal wave power")
    json.dump(res, open(os.path.join(OUT, "global_estimate.json"), "w"), indent=1)
    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK2, GRID = "#666666", "#e5e5e5"
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left"})
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), constrained_layout=True)
    cols = {"California": "#257de0", "Maine": "#f47230", "Norway": "#00b894"}
    bins = np.linspace(1, 6, 26)
    for reg, G in regions.items():
        ax[0].hist(G, bins=bins, histtype="step", lw=1.4, color=cols.get(reg, INK2), density=True, label=f"{reg} (n = {len(G)})")
    ax[0].set_xlabel("coastline length / chord (800 m stretches)")
    ax[0].set_ylabel("density")
    ax[0].legend(fontsize=6)
    ax[0].grid(color=GRID, lw=0.5)
    ax[0].set_title("a   Coastline length ratio")
    ax[1].hist(Rreal, bins=40, color="#257de0", alpha=0.85, label="real rocky coastlines")
    ax[1].hist(R0, bins=40, color="#9c9c9c", alpha=0.7, label="smooth coastline, same rock")
    for v, lab in ((0.07, "seafloor DAS"), (0.10, "global noise model")):
        ax[1].axvline(v, color="#191919", lw=0.8, ls=":")
        ax[1].text(v, ax[1].get_ylim()[1] * 0.92, lab, rotation=90, va="top", ha="right", fontsize=5.5, color=INK2)
    ax[1].set_xlabel("energy reflected by rocky coasts (fraction)")
    ax[1].set_ylabel("Monte Carlo samples")
    ax[1].legend(fontsize=6, loc="upper right")
    ax[1].grid(color=GRID, lw=0.5)
    ax[1].set_title("b   Global rocky-coast reflection")
    fig.savefig(os.path.join(OUT, "global_estimate.png"), dpi=300)
    print("saved", os.path.join(OUT, "global_estimate.png"))


if __name__ == "__main__":
    main()
