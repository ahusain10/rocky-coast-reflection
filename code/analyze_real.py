"""Analysis of hp-FEM absorption on the real coastline pieces (solve_real.py).

usage: python -P -E analyze_real.py
Per site and alpha: mean absorbed fraction A over pieces at MHW, MHW+1 and the 8 m-smoothed MHW;
paired change dA = A(MHW+1) - A(MHW); small-scale contribution A(MHW) - A(smooth); flat-coast A0.
Writes ../results/real_solver/summary_real.csv and real_absorption.png.
"""
import os, csv, glob
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RS = os.path.join(HERE, "..", "results", "real_solver")
ST = os.path.join(HERE, "..", "results", "coast_v2", "site_table.csv")
ORDER = ["trinidad", "mendocino", "point_arena", "salt_point", "bodega_head", "point_reyes", "sea_ranch",
         "davenport", "pigeon_point", "monterey_pg", "point_lobos", "bigsur", "montana_de_oro", "palos_verdes",
         "la_jolla", "acadia_schoodic", "pemaquid", "cape_elizabeth", "otter_cliffs", "bold_coast"]


def main():
    rows = []
    for f in glob.glob(os.path.join(RS, "solve_*.csv")):
        if "_test" in os.path.basename(f) or "_p5" in os.path.basename(f):
            continue
        rows += list(csv.DictReader(open(f)))
    for r in rows:
        for k in ("piece", "chord", "G_arc", "wavelength", "alpha", "A_piece", "A_surf", "A_flux"):
            r[k] = float(r[k])
    bal = np.array([abs(r["A_surf"] - r["A_flux"]) for r in rows])
    print(f"{len(rows)} solves; energy balance max {bal.max():.1e}, median {np.median(bal):.1e}")
    site_tab = {r["site"]: r for r in csv.DictReader(open(ST))}
    A = {}
    for r in rows:
        A[(r["site"], int(r["piece"]), r["level"], r["alpha"])] = r["A_piece"]
    sites = [s for s in ORDER if any(k[0] == s for k in A)]
    alphas = sorted(set(k[3] for k in A))
    out = []
    print(f"\n{'site':16s} {'alpha':>5s} {'A0':>6s} {'smooth':>7s} {'MHW':>6s} {'MHW+1':>6s} {'dA/m':>7s} {'small':>6s} n")
    for s in sites:
        pieces = sorted(set(k[1] for k in A if k[0] == s))
        for a in alphas:
            A0 = 4 * a / (1 + a) ** 2
            m0 = np.array([A[(s, p, "MHW", a)] for p in pieces])
            m1 = np.array([A[(s, p, "MHW+1", a)] for p in pieces])
            sm = np.array([A[(s, p, "MHWsmooth", a)] for p in pieces])
            out.append(dict(site=s, alpha=a, n_pieces=len(pieces), A_flat=A0, A_smooth=sm.mean(), A_MHW=m0.mean(),
                            A_MHW1=m1.mean(), dA_per_m=(m1 - m0).mean(), dA_small=(m0 - sm).mean(),
                            dA_law=float(site_tab[s]["dA_per_m_a02"]) if a == 0.2 else np.nan))
            if a == 0.2:
                o = out[-1]
                print(f"{s:16s} {a:5.2f} {A0:6.3f} {o['A_smooth']:7.3f} {o['A_MHW']:6.3f} {o['A_MHW1']:6.3f} "
                      f"{o['dA_per_m']:+7.3f} {o['dA_small']:+6.3f} {len(pieces)}")
    with open(os.path.join(RS, "summary_real.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    print("\nAcross sites (site means), per alpha:")
    for a in alphas:
        o = [r for r in out if r["alpha"] == a]
        d = np.array([r["dA_per_m"] for r in o])
        g = np.array([r["A_MHW"] - r["A_flat"] for r in o])
        sm = np.array([r["dA_small"] for r in o])
        nneg = int(np.sum(d < 0))
        print(f"  alpha={a:4.2f}: A_flat={o[0]['A_flat']:.3f}  A_MHW median {np.median([r['A_MHW'] for r in o]):.3f} "
              f"(gain over flat {np.median(g):+.3f})  dA per m: median {np.median(d):+.3f} "
              f"IQR {np.percentile(d, 25):+.3f}..{np.percentile(d, 75):+.3f}; negative at {nneg}/{len(d)} sites "
              f"(sign p={stats.binomtest(nneg, len(d)).pvalue:.3g}; Wilcoxon p={stats.wilcoxon(d).pvalue:.3g}); "
              f"small-scale (<8 m) share median {np.median(sm):+.3f}")
    # piece-level paired test at alpha = 0.2
    d_p = np.array([A[(s, p, "MHW+1", 0.2)] - A[(s, p, "MHW", 0.2)] for (s, p, l, a) in A if l == "MHW" and a == 0.2])
    print(f"\nPiece level (alpha 0.2): n={len(d_p)}, median dA {np.median(d_p):+.3f}, negative {np.sum(d_p < 0)}/{len(d_p)}, "
          f"Wilcoxon p={stats.wilcoxon(d_p).pvalue:.3g}")
    o2 = [r for r in out if r["alpha"] == 0.2]
    rho, p = stats.spearmanr([r["dA_per_m"] for r in o2], [float(site_tab[r["site"]]["dG_rel_per_m"]) for r in o2])
    print(f"dA (FEM) vs dG/G per m (lidar), Spearman rho={rho:+.2f} p={p:.3f}")
    print(f"law-based estimate (Step 3b, alpha 0.2): median {np.nanmedian([r['dA_law'] for r in o2]):+.4f} per m")

    # figure
    fig, ax = plt.subplots(1, 2, figsize=(16, 5))
    x = np.arange(len(sites))
    w = 0.2
    for i, (key, lab, c) in enumerate((("A_flat", "straight coast", "0.75"), ("A_smooth", "MHW smoothed (<8 m removed)", "tab:gray"),
                                       ("A_MHW", "today's shoreline (MHW)", "tab:blue"), ("A_MHW1", "after 1 m rise (MHW+1)", "tab:red"))):
        ax[0].bar(x + (i - 1.5) * w, [r[key] for r in o2], w, color=c, label=lab)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([s.replace("_", " ") for s in sites], rotation=60, ha="right", fontsize=8)
    ax[0].set_ylabel("absorbed fraction of incident wave energy")
    ax[0].set_ylim(0, 1)
    ax[0].set_title("hp-FEM on real coastlines, α = 0.2 (local rock absorption)")
    ax[0].legend(fontsize=8)
    for a, c in zip(alphas, plt.cm.viridis(np.linspace(0, 0.9, len(alphas)))):
        d = [r["dA_per_m"] for r in out if r["alpha"] == a]
        ax[1].plot(np.sort(d), np.linspace(0, 1, len(d)), "o-", color=c, ms=3, label=f"α = {a:g}")
    ax[1].axvline(0, color="k", lw=0.7)
    ax[1].set_xlabel("change in absorbed fraction for 1 m of sea-level rise (site mean)")
    ax[1].set_ylabel("cumulative fraction of sites")
    ax[1].set_title("H3 on real geometry: distribution over 20 sites")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RS, "real_absorption.png"), dpi=140)
    print("saved", os.path.join(RS, "real_absorption.png"))


if __name__ == "__main__":
    main()
