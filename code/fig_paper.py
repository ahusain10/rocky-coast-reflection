"""Paper figures 2-4 from the mild-slope results (system Python).

Fig. 2: wave amplitude in front of a real coastline piece and the straight reference (from fig_real_field.py).
Fig. 3: absorption gain (a) by site, (b) by wave angle, (c) by model variant.
Fig. 4: (a) gain against the piece's arc/chord ratio with the sub-wavelength law, (b) change per metre of
sea-level rise by site.
usage: python -P -E fig_paper.py [field_site] [field_piece]  ->  ../manuscript/figures/fig2_field.png, fig3_gain.png, fig4_scale_slr.png
"""
import os, sys, csv, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(HERE, "..", "results", "real_solver_depth")
RS = os.path.join(HERE, "..", "results", "real_solver")
FIG = os.path.join(HERE, "..", "manuscript", "figures")
sys.path.insert(0, HERE)
from analyze_depth import ORDER, constant_depth

INK, INK2, GRID, LAND = "#191919", "#666666", "#e5e5e5", "#d6d6d6"
# ordinal blue steps (darker = more reflective rock, smaller alpha)
ALPHA_COL = {0.05: "#0e3d7e", 0.1: "#1b64be", 0.2: "#338ced", 0.5: "#84b9f3"}
# categorical slots 1-3 (validated all-pairs) + neutral grey for the constant-depth reference
VAR_COL = {"cd": "#9c9c9c", "0": "#257de0", "spread": "#f47230", "clim": "#00b894"}
VAR_LAB = {"cd": "constant depth, normal incidence", "0": "real seabed, normal incidence",
           "spread": "real seabed, ±45° spread", "clim": "real seabed, observed wave directions"}
SITE_LAB = {"trinidad": "Trinidad", "mendocino": "Mendocino", "point_arena": "Point Arena", "salt_point": "Salt Point",
            "bodega_head": "Bodega Head", "point_reyes": "Point Reyes", "sea_ranch": "Sea Ranch", "davenport": "Davenport",
            "pigeon_point": "Pigeon Point", "monterey_pg": "Monterey (Pacific Grove)", "point_lobos": "Point Lobos",
            "bigsur": "Big Sur", "montana_de_oro": "Montaña de Oro", "palos_verdes": "Palos Verdes", "la_jolla": "La Jolla",
            "acadia_schoodic": "Schoodic (Acadia)", "pemaquid": "Pemaquid", "cape_elizabeth": "Cape Elizabeth",
            "otter_cliffs": "Otter Cliffs (Acadia)", "bold_coast": "Bold Coast"}

plt.rcParams.update({"font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})


def load_summary():
    rows = list(csv.DictReader(open(os.path.join(RD, "summary_depth.csv"))))
    for r in rows:
        for k in r:
            if k != "site":
                r[k] = float(r[k]) if r[k] not in ("", "nan") else np.nan
    pieces = list(csv.DictReader(open(os.path.join(RD, "pieces_depth.csv"))))
    for r in pieces:
        for k in r:
            if k not in ("site", "level", "sheltered"):
                r[k] = float(r[k]) if r[k] not in ("", "nan") else np.nan
    return rows, pieces


def fig2(site, k):
    f = os.path.join(RD, f"field_{site}_p{k}.npz")
    if not os.path.exists(f):
        print("no field file", f)
        return
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
                                                          "#2370cd", "#1757ac", "#0e3d7e"])
    d = np.load(f)
    vmax = np.nanpercentile(np.r_[d["real_U"].ravel(), d["str_U"].ravel()], 99)
    fig, ax = plt.subplots(2, 1, figsize=(7.1, 5.6), constrained_layout=True)
    xl = (d["real_X"].min(), d["real_X"].max())
    yl = (min(d["real_Y"].min(), d["str_Y"].min()), max(d["real_Y"].max(), d["str_Y"].max()))
    for i, (key, lab) in enumerate((("real", "a   Real coastline (mean high water, 1 m lidar)"),
                                    ("str", "b   Straight coast over the same cross-shore seabed"))):
        X, Y, U, H, C = d[f"{key}_X"], d[f"{key}_Y"], d[f"{key}_U"], d[f"{key}_H"], d[f"{key}_coast"]
        ax[i].set_facecolor(LAND)
        im = ax[i].pcolormesh(X, Y, U, cmap=cmap, vmin=0, vmax=vmax, shading="auto", rasterized=True)
        cs = ax[i].contour(X, Y, H, levels=[5, 10, 20], colors=INK2, linewidths=0.4)
        ax[i].clabel(cs, fmt="%d m", fontsize=5.5, inline=True)
        ax[i].plot(C[:, 0], C[:, 1], color=INK, lw=0.6)
        ax[i].set_aspect("equal")
        ax[i].set_xlim(*xl)
        ax[i].set_ylim(*yl)
        ax[i].set_title(lab)
        ax[i].set_ylabel("offshore (m)")
    ax[1].set_xlabel("along the coast (m)")
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.01)
    cb.set_label("wave amplitude / incident amplitude")
    out = os.path.join(FIG, "fig2_field.png")
    fig.savefig(out, dpi=300)
    print("saved", out)


def fig3(rows):
    alphas = sorted(set(r["alpha"] for r in rows))
    sites = [s for s in ORDER if any(r["site"] == s for r in rows)]
    fig = plt.figure(figsize=(7.1, 4.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1])
    a = fig.add_subplot(gs[:, 0])
    b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[1, 1])
    # a: gain by site (observed wave directions; spread where a site has no exposed piece)
    # a: reflected energy, straight coast (open) -> real coastline (filled), observed wave directions
    # (±45° spread for Point Reyes, whose pieces all face away from the buoy climate)
    y = np.arange(len(sites))[::-1].astype(float)
    for al, off in ((0.05, 0.17), (0.2, -0.17)):
        for i, s in enumerate(sites):
            r = next(q for q in rows if q["site"] == s and q["alpha"] == al)
            m = "clim" if np.isfinite(r["gain_clim"]) else "spread"
            rs, rr = 1 - r[f"A_str_{m}"], 1 - r[f"A_net_{m}"]
            a.plot([rs, rr], [y[i] + off] * 2, "-", color=ALPHA_COL[al], lw=0.8, alpha=0.6)
            a.plot(rs, y[i] + off, "o", ms=4, mfc="white", mec=ALPHA_COL[al], mew=1.0,
                   label=f"straight coast, α = {al:g}" if i == 0 else None)
            a.plot(rr, y[i] + off, "o", ms=4.5, color=ALPHA_COL[al], mec="white", mew=0.5,
                   label=f"real coastline, α = {al:g}" if i == 0 else None)
    a.set_yticks(y)
    a.set_yticklabels([SITE_LAB[s] for s in sites])
    a.set_xlabel("fraction of incident wave energy reflected")
    a.set_xlim(0, 0.9)
    a.grid(axis="x", color=GRID, lw=0.5)
    a.set_title("a   Reflection at each site", pad=30)
    a.legend(loc="lower center", bbox_to_anchor=(0.45, 1.03), ncol=2, fontsize=5.5, handletextpad=0.3, columnspacing=1.0)
    # b: gain by angle
    thetas = sorted(float(k[len("gain_th"):]) for k in rows[0] if k.startswith("gain_th"))
    for al in alphas:
        G = np.array([[r[f"gain_th{t:+.0f}"] for t in thetas] for r in rows if r["alpha"] == al])
        b.fill_between(thetas, np.nanpercentile(G, 25, axis=0), np.nanpercentile(G, 75, axis=0), color=ALPHA_COL[al], alpha=0.15, lw=0)
        b.plot(thetas, np.nanmedian(G, axis=0), "-", color=ALPHA_COL[al], lw=1.5)
        b.text(thetas[-1] + 2, np.nanmedian(G, axis=0)[-1], f"α = {al:g}", va="center", fontsize=6, color=INK)
    b.axhline(1, color=INK2, lw=0.6)
    b.set_xlim(thetas[0] - 3, thetas[-1] + 24)
    b.set_xticks(thetas)
    b.set_xlabel("wave angle at the offshore depth (°)")
    b.set_ylabel("gain (median, IQR)")
    b.grid(axis="y", color=GRID, lw=0.5)
    b.set_title("b   Gain by wave angle")
    # c: by model variant
    cd = constant_depth()
    x = np.arange(len(alphas))
    for i, v in enumerate(("cd", "0", "spread", "clim")):
        med, lo, hi = [], [], []
        for al in alphas:
            g = np.array(cd.get(al, [])) if v == "cd" else np.array([r[f"gain_{v}"] for r in rows if r["alpha"] == al])
            g = g[np.isfinite(g)]
            med.append(np.median(g))
            lo.append(np.percentile(g, 25))
            hi.append(np.percentile(g, 75))
        med, lo, hi = map(np.array, (med, lo, hi))
        c.errorbar(x + (i - 1.5) * 0.15, med, yerr=[med - lo, hi - med], fmt="o", ms=4, color=VAR_COL[v], capsize=2,
                   lw=1, label=VAR_LAB[v])
    c.axhline(1, color=INK2, lw=0.6)
    c.set_xticks(x)
    c.set_xticklabels([f"α = {al:g}" for al in alphas])
    c.set_ylabel("gain (median, IQR over sites)")
    c.grid(axis="y", color=GRID, lw=0.5)
    c.legend(fontsize=5.5, loc="upper right")
    c.set_title("c   Model variants")
    out = os.path.join(FIG, "fig3_gain.png")
    fig.savefig(out, dpi=300)
    print("saved", out)


def fig4(rows, pieces):
    meta = json.load(open(os.path.join(RS, "pieces", "pieces.json")))
    garc = {(s, int(i["piece"])): i["G_arc"] for s in meta for i in meta[s]["pieces"] if i["level"] == "MHW"}
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.0), constrained_layout=True)
    G = np.linspace(1, 5.2, 100)
    for al in (0.05, 0.2):
        pr = [p for p in pieces if p["level"] == "MHW" and p["alpha"] == al]
        x = np.array([garc[(p["site"], int(p["piece"]))] for p in pr])
        yv = np.array([p["A_net_spread"] / p["A_str_spread"] for p in pr])
        ax[0].plot(x, yv, "o", ms=3.5, color=ALPHA_COL[al], mec="white", mew=0.5, label=f"hp-FEM, α = {al:g}")
        law = 4 * al * G / (1 + al * G) ** 2 / (4 * al / (1 + al) ** 2)
        ax[0].plot(G, law, "--", color=ALPHA_COL[al], lw=1, label=f"equation (1), G = length/chord, α = {al:g}")
    ax[0].axhline(1, color=INK2, lw=0.6)
    ax[0].set_xlabel("coastline length / chord of the piece (at 0.5 m)")
    ax[0].set_ylabel("absorption gain (±45° spread)")
    ax[0].grid(color=GRID, lw=0.5)
    ax[0].legend(fontsize=5.5)
    ax[0].set_title("a   Gain and coastline length")
    sites = [s for s in ORDER if any(r["site"] == s for r in rows)]
    y = np.arange(len(sites))[::-1].astype(float)
    for al, off in ((0.05, 0.15), (0.2, -0.15)):
        d = [next(r for r in rows if r["site"] == s and r["alpha"] == al)["dA_spread"] for s in sites]
        ax[1].plot(np.array(d) * 100, y + off, "o", ms=4, color=ALPHA_COL[al], mec="white", mew=0.6, label=f"α = {al:g}")
    ax[1].axvline(0, color=INK2, lw=0.6)
    ax[1].set_yticks(y)
    ax[1].set_yticklabels([SITE_LAB[s] for s in sites], fontsize=5.5)
    ax[1].set_xlabel("change in absorption per 1 m of rise (percentage points)")
    ax[1].grid(axis="x", color=GRID, lw=0.5)
    ax[1].legend(fontsize=6)
    ax[1].set_title("b   Sea-level rise")
    out = os.path.join(FIG, "fig4_scale_slr.png")
    fig.savefig(out, dpi=300)
    print("saved", out)


def main():
    a = sys.argv[1:]
    os.makedirs(FIG, exist_ok=True)
    rows, pieces = load_summary()
    fig2(a[0] if a else "monterey_pg", int(a[1]) if len(a) > 1 else 0)
    fig3(rows)
    fig4(rows, pieces)


if __name__ == "__main__":
    main()
