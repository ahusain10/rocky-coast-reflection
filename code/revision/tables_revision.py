"""Extended Data tables of the revised manuscript (system Python). Writes only to manuscript_revised/.

usage: python -P -E tables_revision.py     (after analyze_revision.py)
Tables 1 (sites), 4 (length ratios) and 5 (sensitivity) reuse the rows of the original tables, which are read and
not changed. Tables 2 (shape x seabed control) and 3 (field comparison) come from results/revision/summary.json.
"""
import os, sys, csv, json, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)
from analyze_depth import ORDER
from sites import SITES

MAN, NEW, RES = (os.path.join(ROOT, d) for d in ("manuscript", "manuscript_revised", "results"))
S = json.load(open(os.path.join(RES, "revision", "summary.json")))


def old(n):
    """An original table. A fresh copy of the repository does not have it yet, so it is built first."""
    p = os.path.join(MAN, f"ed_table{n}.tex")
    if not os.path.exists(p):
        import extended_data
        getattr(extended_data, f"table{n}")()
    return open(p, encoding="utf-8").read()


def write(n, text):
    os.makedirs(NEW, exist_ok=True)
    with open(os.path.join(NEW, f"ed_table{n}.tex"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("wrote table", n)


def body(t):
    """Rows of a table, without rules."""
    b = t[t.index(r"\hline") + 6: t.rindex(r"\hline")]
    return [r.strip() for r in b.split("\n") if r.strip() and r.strip() != r"\hline"]


# detailed geological maps behind the rock names (the state maps are cited in the caption)
MAP = dict(salt_point="Blake2002", bodega_head="Blake2002", sea_ranch="Blake2002", point_reyes="Clark1997", davenport="Brabb1997",
           pigeon_point="Brabb1998", monterey_pg="Wagner2002", point_lobos="Wagner2002", palos_verdes="Saucedo2016", la_jolla="Kennedy2008")


def table1():
    rows = body(old(1))[1:]
    assert len(rows) == 20
    tide = {s["name"]: s.get("tide", "--") for s in SITES}
    rock = {s["name"]: s["rock"] for s in SITES}
    out = []
    for s, r in zip(ORDER, rows):
        c = [x.strip() for x in r.rstrip("\\ ").split("&")]
        assert len(c) == 13, r
        c[2] = r"\raggedright " + rock[s] + (r"\cite{" + MAP[s] + "}" if s in MAP else "")
        c.insert(4, tide[s])
        out.append(" & ".join(c) + r" \\")
    write(1, r"""\begin{table}[p]
\centering\scriptsize
\setlength{\tabcolsep}{3pt}
\caption{\textbf{The 20 rocky sites.} Location (mean of the chord midpoints of the stretches), rock, NOAA wave buoy and tide
station, median peak period $T_p$ and significant wave height $H_s$ at the buoy, number $N$ of stretches, mean ratio $G$ of
shoreline length to chord, effective dimension $D$ of the high-water shoreline over 4 to 32\,m, mean offshore depth $h_0$ of the
stretches, gain in absorption over the straight reference ($\pm45^\circ$ spread) for $\alpha = 0.05$ and $0.2$, and reflected
fraction for $\alpha = 0.2$ (straight $\rightarrow$ mapped, $\pm45^\circ$ spread). The two sites without a tide station use a fixed
mean high water level (Methods). Rocks follow the geological maps of California\cite{Jennings2010} and Maine\cite{Osberg1985} and, where a
reference is given in the table, a more detailed map. Where terrace or dune deposits cover the shore, we name the nearest mapped bedrock.}
\label{tab:sites}
\renewcommand{\baselinestretch}{1.1}\selectfont
\resizebox{\textwidth}{!}{%
\begin{tabular}{llp{5.4cm}llrrrrrrrrl}
\hline
Site & Lat, Lon & Rock & Buoy & Tide & $T_p$ (s) & $H_s$ (m) & $N$ & $G$ & $D$ & $h_0$ (m) & gain$_{0.05}$ & gain$_{0.2}$ & reflection$_{0.2}$ \\
\hline
""" + "\n".join(out) + "\n" + r"""\hline
\end{tabular}}
\end{table}
""")


def table2():
    C = S["control"]
    assert C["n_sites"] == 20 and C["n_stretches"] == 77, "control runs incomplete"
    iq = lambda d: f"{d['ratio']:.2f} ({d['iqr'][0]:.2f}--{d['iqr'][1]:.2f})"
    out = []
    for a in ("0.05", "0.1", "0.2", "0.3", "0.5"):
        d = C[a]
        r = d["R"]
        out.append(f"{a} & " + " & ".join(f"{100 * r[k]:.1f}" for k in ("str_prof", "str_2d", "map_prof", "map_2d")) + f" & {iq(d['shape_on_profile'])} & {iq(d['shape_on_2d'])} & "
                   f"{iq(d['shape_on_2dfill'])} & {iq(d['seabed_on_straight'])} & {iq(d['seabed_on_mapped'])}" + r" \\")
    write(2, r"""\begin{table}[p]
\centering\scriptsize
\setlength{\tabcolsep}{3pt}
\caption{\textbf{Shoreline crossed with seabed.} Reflected energy (\%) at normal incidence for the four combinations of straight or
mapped shoreline and common cross-shore profile or two-dimensional (2-D) seabed, as medians over the 20 sites, and ratios of the
reflected energy as median (interquartile range) over sites. The ratios for the shoreline compare mapped with straight on the same
seabed. In the column marked `filled', former land cells seaward of the straight shoreline take the median sea depth of their row in place of the
2\,m depth floor. The ratios for the seabed compare the 2-D seabed with the common profile under the same shoreline.}
\label{tab:control}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrrccccc}
\hline
 & \multicolumn{2}{c}{straight shoreline} & \multicolumn{2}{c}{mapped shoreline} & \multicolumn{3}{c}{effect of the shoreline} & \multicolumn{2}{c}{effect of the 2-D seabed} \\
$\alpha$ & profile & 2-D & profile & 2-D & on profile & on 2-D & on 2-D, filled & straight & mapped \\
\hline
""" + "\n".join(out) + "\n" + r"""\hline
\end{tabular}}
\end{table}
""")


def table3():
    Fd = S["field"]
    val = json.load(open(os.path.join(RES, "real_solver_depth", "validation.json")))
    pct = lambda v: f"{100 * v[0]:.1f} ({100 * v[1]:.1f}--{100 * v[2]:.1f})" if v[1] >= 0 else f"{100 * v[0]:.1f} (${100 * v[1]:.1f}$ to {100 * v[2]:.1f})"
    al = lambda d: f"{d['alpha']:.2f} ({min(d['range']):.2f}--{max(d['range']):.2f})"
    rows = []

    def add(label, key):
        if key in Fd:
            d = Fd[key]
            rows.append(f"{label} & {al(d)} & {pct(d['asilomar'])} & {pct(d['china_rock'])}" + r" \\")

    add("Mapped, stretch estimate", "net_extra0")
    for k, lab in (("normal", "Mapped, stretch estimate, normal incidence"), ("climate", "Mapped, stretch estimate, buoy directions")):
        v = val[k]
        g = lambda s: pct([v[s]["R_pred"], *v[s]["R_pred_range"]])
        rows.append(f"{lab} & {v['alpha']:.2f} ({min(v['alpha_range']):.2f}--{max(v['alpha_range']):.2f}) & {g('asilomar')} & {g('china_rock')}" + r" \\")
    for e in (1, 2):
        add(f"Mapped, stretch estimate, padding widened by {e}$\\lambda_0$", f"net_extra{e}")
    add("Mapped, whole period", "cell_extra0")
    for e in (1, 2):
        add(f"Mapped, whole period, padding widened by {e}$\\lambda_0$", f"cell_extra{e}")
    add("Mapped, flux through the stretch", "direct_extra0")
    for e in (1, 2):
        add(f"Mapped, flux through the stretch, padding widened by {e}$\\lambda_0$", f"direct_extra{e}")
    add("Straight, calibrated on its own", "straight_extra0")
    v = val["spread"]
    rows.append(f"Straight, admittance of the mapped shore & {v['alpha']:.2f} & {100 * v['asilomar']['R_straight']:.1f} & {100 * v['china_rock']['R_straight']:.1f}" + r" \\")
    rows.append(r"\hline" + "\n" + r"Measured by wave buoys in 10 to 40\,m of water\cite{Collins2024} & -- & 3 to 5 & 3 to 6 \\" + "\n" + r"Measured by the buoy closest to the shore\cite{Collins2024} & -- & 3 & 3 \\")
    write(3, r"""\begin{table}[p]
\centering\small
\caption{\textbf{Field comparison on the Monterey Peninsula.} Boundary admittance $\alpha$ calibrated to a reflected fraction of $0.08$
at Hopkins Marine Station, and the reflected energy that the model then gives at the two other sites. Brackets give the sensitivity
to a calibration target between $0.10$ and $0.06$. Rows use the $\pm45^\circ$ spread unless stated otherwise. For the buoy directions, Hopkins uses normal
incidence because it is sheltered.}
\label{tab:field}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccc}
\hline
Model & $\alpha$ & Asilomar (\%) & China Rock (\%) \\
\hline
""" + "\n".join(rows) + "\n" + r"""\hline
\end{tabular}}
\end{table}
""")


def table4():
    t = old(3)
    b = t[t.index(r"\begin{tabular}"):]
    write(4, r"""\begin{table}[p]
\centering\small
\caption{\textbf{Length ratio of rocky shorelines in three regions.} Ratio of shoreline length (simplified at $0.5$\,m) to chord for
every valid stretch of about 800\,m. The first two rows combine the US sites. The Norwegian rows are 11 windows of $3\times3$\,km in the
Kartverket 1\,m lidar terrain model, with the location of the window centre and the contour $0.5$\,m above the flattened sea. Nine of
the 11 windows gave usable stretches.}
\label{tab:ratio}
""" + b)


def table5():
    t = old(2)
    rows = [r for r in body(t)[1:] if not r.startswith("Polynomial")]
    assert len(rows) == 20
    D = {"": {}, "_p5": {}}
    for s in ORDER:
        for tag in D:
            for r in csv.DictReader(open(os.path.join(RES, "real_solver_depth", f"solve_{s}{tag}.csv"))):
                D[tag][(s, r["piece"], r["geom"], r["theta"], r["alpha"])] = r

    def gain(d, s, th, a):
        m, q = d[(s, "0", "MHW", th, a)], d[(s, "0", "STR_MHW", th, a)]
        P, L, A, B = float(m["P"]), float(m["chord"]), float(m["A_cell"]), float(q["A_cell"])
        return (A * P - B * (P - L)) / L / B

    for th in ("0.0", "30.0"):
        for a in ("0.05", "0.2"):
            g, b = np.array([gain(D["_p5"], s, th, a) for s in ORDER]), np.array([gain(D[""], s, th, a) for s in ORDER])
            e = 100 * abs(g / b - 1)
            rows.append(f"Polynomial order 5 (baseline 4) & {float(th):.0f}$^\\circ$ & {a} & {np.median(g):.2f} ({np.median(b):.2f}) & {np.median(e):.3f}\\% & {e.max():.3f}\\%" + r" \\")
    write(5, r"""\begin{table}[p]
\centering\small
\caption{\textbf{Sensitivity of the gain to the model choices.} One stretch per site (20 stretches) at mean high water. The gain
column gives the median over sites for the variant, with the baseline in brackets. The last two columns give the median and the largest
relative change of the gain at a site. Here $\lambda_{10}$ is the wavelength at 10\,m depth.}
\label{tab:sens}
\begin{tabular}{lrrrrr}
\hline
Variant & $\theta$ & $\alpha$ & median gain & median $|\Delta|$ & largest $|\Delta|$ \\
\hline
""" + "\n".join(rows) + "\n" + r"""\hline
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    for f in (table1, table2, table3, table4, table5):
        try:
            f()
        except AssertionError as e:
            print(f.__name__, "SKIPPED:", e)
