"""Figure 5: field validation and global estimate (system Python).

a: reflected energy fraction against the rock admittance alpha for the Hopkins stretch (calibration to the
   measured R^2 = 0.08) and the China Rock and Asilomar stretches (ROXSI, measured 3-6%), real coastline
   (solid) and straight coast of the same rock (dashed); the calibrated alpha and its range shaded.
b: length-to-chord ratio of 800 m stretches of rocky coastline in California, Maine and Norway.
c: Monte Carlo distribution of the energy reflected by the world's rocky coasts, real geometry vs smooth
   coastline of the same rock, with coastal reflection inferred independently from seafloor fibre-optic
   sensing off Toulon (R^2 ~ 0.07, range 0.06-0.10).
usage: python -P -E fig5_validation_global.py  ->  ../manuscript/figures/fig5_validation_global.png
"""
import os, csv, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
RD = os.path.join(RES, "real_solver_depth")
FIG = os.path.join(HERE, "..", "manuscript", "figures")
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
SITE_COL = {"hopkins": "#9c9c9c", "china_rock": "#257de0", "asilomar": "#f47230"}
SITE_LAB = {"hopkins": "Hopkins (calibration)", "china_rock": "China Rock (prediction)", "asilomar": "Asilomar (prediction)"}
REG_COL = {"California": "#257de0", "Maine": "#f47230", "Norway": "#00b894"}
THETAS = [-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0]
plt.rcParams.update({"font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})


def reflection_curves():
    rows = list(csv.DictReader(open(os.path.join(RD, "validation.csv"))))
    for r in rows:
        for k in r:
            if k not in ("site", "geom", "role"):
                r[k] = float(r[k])
    alphas = sorted(set(r["alpha"] for r in rows))
    cw = np.cos(np.radians(THETAS))
    out = {}
    for s in ("hopkins", "china_rock", "asilomar"):
        Rr, Rs = [], []
        for a in alphas:
            An, As = [], []
            for th in THETAS:
                rr = next(r for r in rows if r["site"] == s and r["geom"] == "real" and r["theta"] == th and r["alpha"] == a)
                st = next(r for r in rows if r["site"] == s and r["geom"] == "straight" and r["theta"] == th and r["alpha"] == a)
                An.append((rr["A_cell"] * rr["P"] - st["A_cell"] * (rr["P"] - rr["chord"])) / rr["chord"])
                As.append(st["A_cell"])
            Rr.append(1 - (cw * np.array(An)).sum() / cw.sum())
            Rs.append(1 - (cw * np.array(As)).sum() / cw.sum())
        out[s] = (np.array(alphas), np.array(Rr), np.array(Rs))
    return out


def main():
    val = json.load(open(os.path.join(RD, "validation.json")))
    glob_ = json.load(open(os.path.join(RES, "global", "global_estimate.json")))
    C = reflection_curves()
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True)
    a_cal = val["spread"]["alpha"]
    lo, hi = sorted(val["spread"]["alpha_range"])
    ax[0].axvspan(lo, hi, color="#e5e5e5", lw=0)
    ax[0].axvline(a_cal, color=INK2, lw=0.6)
    ax[0].axhspan(0.03, 0.06, color="#f2d5c4", alpha=0.5, lw=0)
    ax[0].plot([a_cal], [0.08], "s", color=SITE_COL["hopkins"], ms=4)
    for s, (a, Rr, Rs) in C.items():
        ax[0].plot(a, Rr, "-", color=SITE_COL[s], lw=1.3, label=SITE_LAB[s])
        ax[0].plot(a, Rs, "--", color=SITE_COL[s], lw=0.8)
    ax[0].text(0.36, 0.42, "dashed: straight coast", fontsize=5.5, color=INK2)
    ax[0].set_xlabel("rock admittance α")
    ax[0].set_ylabel("energy reflected")
    ax[0].set_xlim(0.15, 0.5)
    ax[0].set_ylim(0, 0.6)
    ax[0].grid(color=GRID, lw=0.5)
    from matplotlib.patches import Patch
    h, l = ax[0].get_legend_handles_labels()
    h.append(Patch(color="#f2d5c4", alpha=0.5)); l.append("measured at the ROXSI arrays")
    ax[0].legend(h, l, fontsize=5.5, loc="upper right")
    ax[0].set_title("a   Field validation")
    regions = {}
    for f in ("us", "norway"):
        p = os.path.join(RES, "length_ratio", f"{f}.csv")
        if os.path.exists(p):
            for r in csv.DictReader(open(p)):
                regions.setdefault(r["region"], []).append(float(r["G"]))
    bins = np.linspace(1, 6, 21)
    ax[1].set_xlim(1, 7.4)
    for reg, G in regions.items():
        ax[1].hist(np.clip(G, 1, 5.99), bins=bins, histtype="step", lw=1.4, color=REG_COL.get(reg, INK2), density=True,
                   label=f"{reg} ({len(G)}; {np.median(G):.1f})")
    ax[1].set_xlabel("coastline length / chord (800 m stretches)")
    ax[1].set_ylabel("density")
    ax[1].legend(fontsize=5.5, loc="upper right", title="stretches; median", title_fontsize=5.5)
    ax[1].grid(color=GRID, lw=0.5)
    ax[1].set_title("b   Coastline length ratio")
    g = glob_["global"]
    for key, lab, col in (("R_smooth", "smooth coastline, same rock", "#9c9c9c"), ("R_real", "real rocky coastlines", "#257de0")):
        q5, q50, q95 = g[key]
        y = 1 if key == "R_real" else 0
        ax[2].plot([q5, q95], [y, y], "-", color=col, lw=3, solid_capstyle="round")
        ax[2].plot([q50], [y], "o", color=col, ms=6, mec="white", mew=0.8)
        ax[2].text(q95 + 0.03, y, lab, va="center", fontsize=6, color=INK)
    ax[2].plot([0.06, 0.10], [2, 2], "-", color=INK, lw=3, solid_capstyle="round")
    ax[2].plot([0.07], [2], "o", color=INK, ms=6, mec="white", mew=0.8)
    ax[2].text(0.13, 2, "seafloor DAS, Toulon", va="center", fontsize=6, color=INK)
    ax[2].set_yticks([])
    ax[2].set_ylim(-0.6, 2.6)
    ax[2].set_xlim(0, 0.75)
    ax[2].set_xlabel("energy reflected by rocky coasts")
    ax[2].grid(axis="x", color=GRID, lw=0.5)
    ax[2].spines["left"].set_visible(False)
    ax[2].set_title("c   Global rocky coasts")
    out = os.path.join(FIG, "fig5_validation_global.png")
    fig.savefig(out, dpi=300)
    print("saved", out)


if __name__ == "__main__":
    main()
