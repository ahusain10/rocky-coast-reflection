"""Extended Data for the paper (.venv; NGSolve only to compute the verification cache once).

ED Table 1: the 20 sites (location, rock, waves, geometry, results).    -> manuscript/ed_table1.tex
ED Table 2: sensitivity of the gain to the model choices.               -> manuscript/ed_table2.tex
ED Fig. 1: verification of the mild-slope solver.                       -> manuscript/figures/ed_fig1_verification.png
ED Fig. 2: super-wavelength (trapping) regime on Koch coasts.           -> manuscript/figures/ed_fig2_trapping.png
usage: ..\\.venv\\Scripts\\python.exe extended_data.py
"""
import os, sys, csv, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sites import SITES
from prefractal import koch_stats

ROOT = os.path.join(HERE, "..")
RES = os.path.join(ROOT, "results")
RD = os.path.join(RES, "real_solver_depth")
MAN = os.path.join(ROOT, "manuscript")
FIG = os.path.join(MAN, "figures")
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
CAT = ["#257de0", "#f47230", "#00b894"]
ALPHA_COL = {0.05: "#0e3d7e", 0.1: "#1b64be", 0.2: "#338ced", 0.5: "#84b9f3"}
plt.rcParams.update({"font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})
LAB = {"trinidad": "Trinidad", "mendocino": "Mendocino", "point_arena": "Point Arena", "salt_point": "Salt Point",
       "bodega_head": "Bodega Head", "point_reyes": "Point Reyes", "sea_ranch": "Sea Ranch", "davenport": "Davenport",
       "pigeon_point": "Pigeon Point", "monterey_pg": "Monterey (Pacific Grove)", "point_lobos": "Point Lobos",
       "bigsur": "Big Sur", "montana_de_oro": "Monta\\~na de Oro", "palos_verdes": "Palos Verdes", "la_jolla": "La Jolla",
       "acadia_schoodic": "Schoodic (Acadia)", "pemaquid": "Pemaquid", "cape_elizabeth": "Cape Elizabeth",
       "otter_cliffs": "Otter Cliffs (Acadia)", "bold_coast": "Bold Coast"}


def rows(path):
    return list(csv.DictReader(open(path)))


def table1():
    wave = {r["site"]: r for r in rows(os.path.join(RES, "wave_climate.csv"))}
    st = {r["site"]: r for r in rows(os.path.join(RES, "coast_v2", "site_table.csv"))}
    summ = rows(os.path.join(RD, "summary_depth.csv"))
    meta = json.load(open(os.path.join(RES, "real_solver", "pieces", "pieces.json")))
    dep = json.load(open(os.path.join(RES, "real_solver", "depth", "depth.json")))
    out = [r"\begin{table}[p]", r"\centering\scriptsize", r"\setlength{\tabcolsep}{3pt}",
           r"\caption*{\textbf{Extended Data Table 1 $|$ The 20 rocky coasts.} The columns give the location (mean of the "
           r"stretches' chord midpoints), the rock, the NOAA NDBC wave buoy with the median peak period $T_p$ and significant "
           r"wave height $H_s$ there (2015--2019), the number $N$ of $\sim$800\,m stretches, the mean length-to-chord ratio "
           r"$\ell/c$ at a 0.5\,m ruler, the high-water dimension $D$ over 4--32\,m, the median offshore depth $h_0$, the "
           r"absorption gain over a straight coast of the same rock and seabed ($\pm45^\circ$ spread) for $\alpha = 0.05$ "
           r"and $0.2$, and the reflected energy for $\alpha = 0.2$ (straight coast $\rightarrow$ real coastline).}",
           r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{llp{4.0cm}lrrrrrrrrl}", r"\hline",
           r"Site & Lat, Lon & Rock & Buoy & $T_p$ (s) & $H_s$ (m) & $N$ & $\ell/c$ & $D$ & $h_0$ (m) & gain$_{0.05}$ & gain$_{0.2}$ & $R^2_{0.2}$ \\",
           r"\hline"]
    for s in SITES:
        n = s["name"]
        pcs = [d for d in dep[n]["pieces"] if d["level"] == "MHW"]
        lat, lon = np.mean([d["lat"] for d in pcs]), np.mean([d["lon"] for d in pcs])
        garc = np.mean([i["G_arc"] for i in meta[n]["pieces"] if i["level"] == "MHW"])
        a05 = next(r for r in summ if r["site"] == n and float(r["alpha"]) == 0.05)
        a2 = next(r for r in summ if r["site"] == n and float(r["alpha"]) == 0.2)
        rock = s["rock"].replace("&", r"\&")
        out.append(f"{LAB[n]} & {lat:.3f}, {lon:.3f} & {rock} & {s['buoy']} & {float(wave[n]['Tp_median']):.1f} & "
                   f"{float(wave[n]['Hs_median']):.1f} & {meta[n]['n_pieces']} & {garc:.2f} & {float(st[n]['D_4_32']):.2f} & "
                   f"{float(a05['h0']):.1f} & {float(a05['gain_spread']):.2f} & {float(a2['gain_spread']):.2f} & "
                   f"{1 - float(a2['A_str_spread']):.2f}$\\rightarrow${1 - float(a2['A_net_spread']):.2f} \\\\")
    out += [r"\hline", r"\end{tabular}}", r"\end{table}"]
    open(os.path.join(MAN, "ed_table1.tex"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("ED Table 1 written")


def table2():
    sens = rows(os.path.join(RD, "sensitivity.csv"))
    labs = {"hmin1": "Depth floor 1\\,m (baseline 2\\,m)", "hmin3": "Depth floor 3\\,m", "sig5": "Seabed smoothing 5\\,m (baseline 10\\,m)",
            "sig20": "Seabed smoothing 20\\,m", "gap2": "Offshore distance $2\\lambda_{10}$ (baseline $\\lambda_{10}$)",
            "p5": "Polynomial order 5 (baseline 4)"}
    out = [r"\begin{table}[p]", r"\centering\small",
           r"\caption*{\textbf{Extended Data Table 2 $|$ Sensitivity of the absorption gain to the model choices.} One stretch "
           r"per site (20), high-water coastline, angles of incidence $0^\circ$ and $30^\circ$. Median gain over the 20 "
           r"sites for each variant (baseline in brackets) and the median and largest relative change of the "
           r"site gains.}",
           r"\begin{tabular}{lrrrrr}", r"\hline",
           r"Variant & $\theta$ & $\alpha$ & median gain (baseline) & median $|\Delta|$ & max $|\Delta|$ \\", r"\hline"]
    for r in sens:
        out.append(f"{labs[r['variant']]} & {float(r['theta']):.0f}$^\\circ$ & {float(r['alpha']):g} & "
                   f"{float(r['gain_median']):.2f} ({float(r['gain_baseline']):.2f}) & "
                   f"{100 * float(r['rel_change_median']):.1f}\\% & {100 * float(r['rel_change_max']):.0f}\\% \\\\")
    out += [r"\hline", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(MAN, "ed_table2.tex"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("ED Table 2 written")


def verification_cache():
    f = os.path.join(RD, "verification.csv")
    if os.path.exists(f):
        return rows(f)
    import solve_depth as sd
    import ngsolve as ng
    ng.SetNumThreads(4)
    T, L = 10.0, 300.0
    q = np.array([[0.0, 0.0], [L, 0.0]])
    out = []
    for th in range(0, 50, 5):
        for al in (0.05, 0.2, 0.5):
            r = sd.solve_cell(q, L, None, T, 100.0, float(th), 2.0, straight=True, alphas=[al], flat_bottom=10.0)[0]
            ex = 4 * al * np.cos(np.radians(th)) / (np.cos(np.radians(th)) + al) ** 2
            out.append(dict(test="flat", theta=th, alpha=al, A=r["A_cell"], A_flux=r["A_flux"], ref=ex))
    hfun = lambda y: 2.0 + 12.0 * 0.5 * (1 - np.cos(np.pi * np.clip(y / 150.0, 0, 1)))
    dep = sd.ProfileDepth(hfun, L, -20.0, 900.0)
    for th in range(0, 50, 10):
        for al in (0.05, 0.2, 0.5):
            r = sd.solve_cell(q, L, dep, T, 160.0, float(th), 2.0, straight=True, alphas=[al])[0]
            ex = sd.ode_straight(hfun, T, r["h0"], float(th), al, 400.0)
            out.append(dict(test="slope", theta=th, alpha=al, A=r["A_cell"], A_flux=r["A_flux"], ref=ex))
            print(f"slope th={th} a={al}: {r['A_cell']:.6f} vs {ex:.6f}", flush=True)
    with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    return rows(f)


def ed_fig1():
    V = verification_cache()
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.3), constrained_layout=True)
    for k, (test, title) in enumerate((("flat", "a   Flat bed"), ("slope", "b   Sloping bed"))):
        for al in (0.05, 0.2, 0.5):
            v = [r for r in V if r["test"] == test and float(r["alpha"]) == al]
            th = [float(r["theta"]) for r in v]
            ax[k].plot(th, [float(r["ref"]) for r in v], "-", color=ALPHA_COL.get(al, "#84b9f3"), lw=1)
            ax[k].plot(th, [float(r["A"]) for r in v], "o", color=ALPHA_COL.get(al, "#84b9f3"), ms=3, mec="white", mew=0.4,
                       label=f"α = {al:g}")
        err = max(abs(float(r["A"]) - float(r["ref"])) for r in V if r["test"] == test)
        ax[k].set_title(title)
        ax[k].set_xlabel("angle of incidence (°)")
        ax[k].text(0.03, 0.74, f"max |FEM − reference| = {err:.1e}", transform=ax[k].transAxes, fontsize=5.5, color=INK2)
        ax[k].grid(color=GRID, lw=0.5)
    ax[0].set_ylabel("absorbed fraction")
    ax[0].legend(fontsize=5.5, loc="center right", bbox_to_anchor=(1.0, 0.3))
    ax[1].text(0.03, 0.68, "lines = exact (a) or 1-D ODE (b)\ndots = hp-FEM", transform=ax[1].transAxes, fontsize=5.5, color=INK2, va="top")
    # c: energy balance over the production runs
    # production runs only: solve_<site>.csv (8,932 runs); variants, the alpha = 0.3 runs and the
    # ruler checks carry a suffix and are left out
    names = {s["name"] for s in SITES}
    bal = []
    for f in glob.glob(os.path.join(RD, "solve_*.csv")):
        b = os.path.basename(f)[6:-4]
        if b not in names:
            continue
        bal += [abs(float(r["A_cell"]) - float(r["A_flux"])) for r in rows(f)]
    bal = np.array(bal)
    ax[2].hist(np.log10(np.maximum(bal, 1e-12)), bins=40, color=CAT[0], edgecolor="white", lw=0.3)
    ax[2].set_xlabel("log$_{10}$ energy-balance error")
    ax[2].set_ylabel("runs")
    ax[2].set_title("c   Energy balance")
    ax[2].grid(axis="y", color=GRID, lw=0.5)
    # d: order 4 vs order 5 on the real coasts
    base, p5 = {}, {}
    for f in glob.glob(os.path.join(RD, "solve_*.csv")):
        b = os.path.basename(f)[6:-4]
        tgt = p5 if b[:-3] in names and b.endswith("_p5") else (base if b in names else None)
        if tgt is None:
            continue
        for r in rows(f):
            tgt[(r["site"], r["piece"], r["geom"], r["theta"], r["alpha"])] = float(r["A_cell"])
    d = np.array([abs(p5[k] - base[k]) for k in p5 if k in base])
    ax[3].hist(np.log10(np.maximum(d, 1e-12)), bins=30, color=CAT[1], edgecolor="white", lw=0.3)
    ax[3].set_xlabel("log$_{10}$ |A(p=5) − A(p=4)|")
    ax[3].set_title("d   Order 4 vs 5")
    ax[3].grid(axis="y", color=GRID, lw=0.5)
    out = os.path.join(FIG, "ed_fig1_verification.png")
    fig.savefig(out, dpi=300)
    print("saved", out, f"| balance median {np.median(bal):.1e} max {bal.max():.1e} | p4-p5 median {np.median(d):.1e} max {d.max():.1e}")


def ed_fig2():
    d = {}
    rs = rows(os.path.join(RES, "sweep_super.csv"))
    n = int(rs[0]["n"])
    kLs = sorted(set(float(r["kL"]) for r in rs))
    alphas = sorted(set(float(r["alpha"]) for r in rs))
    fig, ax = plt.subplots(1, len(kLs), figsize=(7.2, 2.4), sharey=True, constrained_layout=True)
    for i, kL in enumerate(kLs):
        for al in alphas:
            v = sorted(((float(r["D"]), float(r["A_surf"])) for r in rs if float(r["kL"]) == kL and float(r["alpha"]) == al))
            col = ALPHA_COL.get(al, "#84b9f3")
            ax[i].plot([x for x, _ in v], [y for _, y in v], "o-", color=col, ms=3, lw=0.8, mec="white", mew=0.4,
                       label=f"α = {al:g}" if i == 0 else None)
            f = lambda D: al * koch_stats(D, n)["G"] - 1.0
            if f(1.55) > 0:
                Ds = brentq(f, 1.0 + 1e-9, 1.55)
                ax[i].axvline(Ds, color=col, lw=0.6, ls=":")
        ax[i].set_title(f"{'abc'[i]}   kL = {kL:g}")
        ax[i].set_xlabel("fractal dimension D")
        ax[i].grid(color=GRID, lw=0.5)
    ax[0].set_ylabel("absorbed fraction")
    ax[0].legend(fontsize=5.5, loc="lower right")
    out = os.path.join(FIG, "ed_fig2_trapping.png")
    fig.savefig(out, dpi=300)
    print("saved", out, f"(n = {n}, alphas {alphas})")


def table3():
    """Length ratios by region; the Norwegian coasts individually."""
    from length_ratio import NORWAY
    us = rows(os.path.join(RES, "length_ratio", "us.csv"))
    no = rows(os.path.join(RES, "length_ratio", "norway.csv"))
    out = [r"\begin{table}[p]", r"\centering\small",
           r"\caption*{\textbf{Extended Data Table 3 $|$ Length-to-chord ratio of rocky coastlines.} Ratio of the "
           r"high-water line's length (simplified at 0.5\,m) to the chord, for every valid $\sim$800\,m stretch. "
           r"For Norway, the data are the Kartverket 1\,m lidar terrain model, with the contour 0.5\,m above the flattened "
           r"sea, and the locations are window centres.}",
           r"\begin{tabular}{llp{5.2cm}rrr}", r"\hline", r"Coast & Lat, Lon & Setting & $N$ & median & IQR \\", r"\hline"]
    for reg in ("California", "Maine"):
        G = np.array([float(r["G"]) for r in us if r["region"] == reg])
        nsite = 15 if reg == "California" else 5
        out.append(f"{reg} (all sites) & & {nsite} sites & {len(G)} & {np.median(G):.2f} & {np.percentile(G, 25):.2f}--{np.percentile(G, 75):.2f} \\\\")
    out.append(r"\hline")
    for name, lat, lon, setting in NORWAY:
        G = np.array([float(r["G"]) for r in no if r["site"] == name])
        lab = {"eigeroy": "Eiger{\\o}y", "andoya": "And{\\o}ya", "nordkapp": "Nordkapp", "karmoy": "Karm{\\o}y", "tjome": "Tj{\\o}me", "aa_lofoten": "{\\AA}, Lofoten", "vardo": "Vard{\\o}"}.get(name, name.capitalize())
        if len(G):
            out.append(f"{lab} & {lat:.2f}, {lon:.2f} & {setting.replace('Moskenesoya', 'Moskenes{\\o}ya')} & {len(G)} & {np.median(G):.2f} & {np.percentile(G, 25):.2f}--{np.percentile(G, 75):.2f} \\\\")
        else:
            out.append(f"{lab} & {lat:.2f}, {lon:.2f} & {setting} & 0 & -- & -- \\\\")
    G = np.array([float(r["G"]) for r in no])
    out += [r"\hline", f"Norway (all) & & & {len(G)} & {np.median(G):.2f} & {np.percentile(G, 25):.2f}--{np.percentile(G, 75):.2f} \\\\",
            r"\hline", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(MAN, "ed_table3.tex"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("ED Table 3 written")


def table4():
    """Field validation numbers for the three directional treatments."""
    v = json.load(open(os.path.join(RD, "validation.json")))
    lab = {"normal": "Normal incidence", "spread": r"$\pm45^\circ$ spread", "climate": "Buoy wave climate"}
    out = [r"\begin{table}[p]", r"\centering\small",
           r"\caption*{\textbf{Extended Data Table 4 $|$ Field validation.} Rock admittance $\alpha$ calibrated at Hopkins "
           r"Marine Station to the measured $R^2 = 0.08$ (range for $0.10$--$0.06$), and the reflected energy fraction "
           r"predicted with that $\alpha$ at the ROXSI arrays, for the real coastline and for a straight coast of the same "
           r"rock. The reflection reported for these sites is $3$--$6\%$. Hopkins faces into Monterey Bay, so its climate weighting "
           r"falls back to normal incidence.}",
           r"\begin{tabular}{lcccccc}", r"\hline",
           r"Directions & $\alpha$ (range) & \multicolumn{2}{c}{China Rock} & \multicolumn{2}{c}{Asilomar} \\",
           r" & & real & straight & real & straight \\", r"\hline"]
    for k in ("normal", "spread", "climate"):
        d = v[k]
        a0, a1 = sorted(d["alpha_range"])
        cell = lambda s: f"{100 * d[s]['R_pred']:.1f}\\% ({100 * d[s]['R_pred_range'][0]:.1f}--{100 * d[s]['R_pred_range'][1]:.1f}) & {100 * d[s]['R_straight']:.0f}\\%"
        out.append(f"{lab[k]} & {d['alpha']:.2f} ({a0:.2f}--{a1:.2f}) & {cell('china_rock')} & {cell('asilomar')} \\\\")
    out += [r"\hline", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(MAN, "ed_table4.tex"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("ED Table 4 written")


if __name__ == "__main__":
    table1()
    table2()
    table3()
    table4()
    ed_fig2()
    ed_fig1()
