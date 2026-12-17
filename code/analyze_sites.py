"""Cross-site analysis of the 20 rocky coasts (topobathy, coast_v2.py) against wave climate.

usage: python -P -E analyze_sites.py
Reads ../results/coast_v2/all_sites.csv and ../results/wave_climate.csv.
Writes ../results/coast_v2/site_table.csv and figures sites_H2.png, sites_H3.png, sites_scale.png.
"""
import os, csv
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
C2 = os.path.join(RES, "coast_v2")
REGION = {"trinidad": "N-CA", "mendocino": "N-CA", "point_arena": "N-CA", "salt_point": "N-CA",
          "bodega_head": "N-CA", "point_reyes": "N-CA", "sea_ranch": "N-CA", "davenport": "C-CA",
          "pigeon_point": "C-CA", "monterey_pg": "C-CA",
          "point_lobos": "C-CA", "bigsur": "C-CA", "montana_de_oro": "C-CA", "palos_verdes": "S-CA",
          "la_jolla": "S-CA", "cape_arago": "OR", "yaquina_head": "OR", "cape_perpetua": "OR",
          "acadia_schoodic": "NE", "pemaquid": "NE", "cape_elizabeth": "NE", "cape_ann": "NE",
          "newport_ri": "NE", "bold_coast": "NE", "otter_cliffs": "NE"}
COL = {"N-CA": "tab:blue", "C-CA": "tab:cyan", "S-CA": "tab:orange", "OR": "tab:green", "NE": "tab:red"}


def read(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (ValueError, TypeError):
                pass
    return rows


def law(x):
    return 4 * x / (1 + x) ** 2


def main():
    geo = read(os.path.join(C2, "all_sites.csv"))
    wave = {r["site"]: r for r in read(os.path.join(RES, "wave_climate.csv"))}
    sites = sorted(set(r["site"] for r in geo), key=lambda s: list(REGION).index(s))
    table = []
    for s in sites:
        rr = {r["level_tag"]: r for r in geo if r["site"] == s}
        m = rr["MHW"]
        h = np.array([rr[t]["above_mhw"] for t in ("MHW", "MHW+0.5", "MHW+1", "MHW+2") if t in rr])
        g = np.array([rr[t]["G_4_16"] for t in ("MHW", "MHW+0.5", "MHW+1", "MHW+2") if t in rr])
        d = np.array([rr[t]["D_4_32"] for t in ("MHW", "MHW+0.5", "MHW+1", "MHW+2") if t in rr])
        dG = np.polyfit(h, g, 1)[0] / g[0]   # relative change of G per metre above MHW
        dD = np.polyfit(h, d, 1)[0]
        w = wave[s]
        row = dict(site=s, region=REGION[s], P_kW_m=w["P_mean_kW_m"], Tp_s=w["Tp_median"],
                   lambda_m=w["wavelength_10m"], length_km=m["length_km"], chord_km=m["chord_km"],
                   n_islands=m["n_islands"], D_4_32=m["D_4_32"], D_8_64=m["D_8_64"],
                   D_64_1024=m["D_64_1024"], G_4_16=m["G_4_16"], G_4_64=m["G_4_64"],
                   G_MSL=rr["MSL"]["G_4_16"] if "MSL" in rr else np.nan,
                   dG_rel_per_m=dG, dD_per_m=dD,
                   dA_per_m_a02=law(0.2 * g[0] * (1 + dG)) - law(0.2 * g[0]),
                   dA_per_m_a05=law(0.5 * g[0] * (1 + dG)) - law(0.5 * g[0]))
        table.append(row)
    with open(os.path.join(C2, "site_table.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
        wr.writeheader()
        wr.writerows(table)
    print(f"{'site':16s} {'reg':5s} {'P':>5s} {'lam':>4s} {'D4-32':>6s} {'D8-64':>6s} {'D64-1k':>6s} "
          f"{'G4-16':>6s} {'dG%/m':>6s} {'dD/m':>7s} {'dA/m(.2)':>8s} {'isl':>4s}")
    for r in table:
        print(f"{r['site']:16s} {r['region']:5s} {r['P_kW_m']:5.1f} {r['lambda_m']:4.0f} {r['D_4_32']:6.3f} "
              f"{r['D_8_64']:6.3f} {r['D_64_1024']:6.3f} {r['G_4_16']:6.3f} {100 * r['dG_rel_per_m']:6.2f} "
              f"{r['dD_per_m']:7.4f} {r['dA_per_m_a02']:8.4f} {int(r['n_islands']):4d}")

    P = np.array([r["P_kW_m"] for r in table])
    print("\nH2: rank correlation with mean wave power (Spearman rho, p)")
    for k in ("D_4_32", "D_8_64", "D_64_1024", "G_4_16", "G_4_64", "n_islands"):
        v = np.array([r[k] for r in table])
        rho, p = stats.spearmanr(P, v)
        print(f"  {k:10s} rho={rho:+.2f}  p={p:.3f}")
    dG = np.array([r["dG_rel_per_m"] for r in table])
    print(f"\nH3: G change per metre above MHW: median {100 * np.median(dG):+.2f}%, "
          f"IQR {100 * np.percentile(dG, 25):+.2f}..{100 * np.percentile(dG, 75):+.2f}%; "
          f"decreasing at {np.sum(dG < 0)}/{len(dG)} sites "
          f"(sign test p={stats.binomtest(int(np.sum(dG < 0)), len(dG)).pvalue:.3f})")
    dA = np.array([r["dA_per_m_a02"] for r in table])
    print(f"    implied change in absorbed fraction per metre (alpha=0.2): median {np.median(dA):+.4f}, "
          f"range {dA.min():+.4f}..{dA.max():+.4f}")
    G = np.array([r["G_4_16"] for r in table])
    print(f"\nSub-wavelength gain G(4->16 m) at MHW: median {np.median(G):.3f}, range {G.min():.3f}..{G.max():.3f}")

    # Figures
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for k, a, lab in (("D_4_32", ax[0], "D (rulers 4–32 m, sub-wavelength)"),
                      ("D_64_1024", ax[1], "D (rulers 64–1024 m, super-wavelength)"),
                      ("G_4_16", ax[2], "perimeter gain G(4→16 m)")):
        for r in table:
            a.scatter(r["P_kW_m"], r[k], color=COL[r["region"]], s=30)
            a.annotate(r["site"].replace("_", " "), (r["P_kW_m"], r[k]), fontsize=6, xytext=(2, 2),
                       textcoords="offset points")
        rho, p = stats.spearmanr(P, [r[k] for r in table])
        a.set_title(f"{lab}\nSpearman ρ = {rho:+.2f} (p = {p:.2f})", fontsize=9)
        a.set_xlabel("mean wave power at buoy (kW/m)")
    for reg, c in COL.items():
        ax[0].scatter([], [], color=c, label=reg)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(C2, "sites_H2.png"), dpi=140)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for s in sites:
        rr = sorted([r for r in geo if r["site"] == s and r["level_tag"] != "MSL"], key=lambda r: r["above_mhw"])
        g0 = rr[0]["G_4_16"]
        reg = REGION[s]
        ax[0].plot([r["above_mhw"] for r in rr], [r["G_4_16"] / g0 for r in rr], "o-", color=COL[reg], ms=3, lw=1)
    ax[0].axhline(1, color="k", lw=0.6)
    ax[0].set_xlabel("contour height above MHW (m)")
    ax[0].set_ylabel("G(4→16 m) / G at MHW")
    ax[0].set_title("H3: does the shoreline get smoother as the sea rises?")
    ax[1].hist(100 * dG, bins=12, color="0.6")
    ax[1].axvline(0, color="k")
    ax[1].set_xlabel("change in G per metre above MHW (%)")
    ax[1].set_ylabel("sites")
    fig.tight_layout()
    fig.savefig(os.path.join(C2, "sites_H3.png"), dpi=140)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    R = 2.0 ** np.arange(0, 12)
    mids = np.sqrt(R[:-1] * R[1:])
    keys = [f"Dloc_{int(v)}" for v in mids]  # same rounding as coast_v2.py
    for s in sites:
        m = next(r for r in geo if r["site"] == s and r["level_tag"] == "MHW")
        dl = [m[k] for k in keys]
        lam = wave[s]["wavelength_10m"]
        ax[0].semilogx(mids, dl, "-", color=COL[REGION[s]], lw=1, alpha=0.8)
        ax[1].semilogx(np.array(mids) / lam, dl, "-", color=COL[REGION[s]], lw=1, alpha=0.8)
    ax[0].set_xlabel("ruler scale r (m)")
    ax[1].set_xlabel("r / λ (local swell wavelength at 10 m depth)")
    for a in ax:
        a.set_ylabel("local D(r) at MHW")
        a.axhline(1, color="k", lw=0.5)
    ax[1].axvline(1, color="k", ls="--", lw=0.8)
    ax[0].set_title("scale-dependent roughness, 20 rocky coasts")
    ax[1].set_title("same, scaled by wavelength (collapse would mean 'roughest at the wave scale')")
    fig.tight_layout()
    fig.savefig(os.path.join(C2, "sites_scale.png"), dpi=140)
    print("saved figures in", C2)


if __name__ == "__main__":
    main()
