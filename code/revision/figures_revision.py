"""Figures of the revised manuscript (system Python). Writes only to manuscript_revised/figures.

usage: python -P -E figures_revision.py [fig1 fig2 fig3 fig4 fig5 ed1 ed2 ed3 ed4 ed5]   (default: all)
Needs results/revision/summary.json (analyze_revision.py).
"""
import os, sys, csv, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)
from analyze_depth import ORDER
from prefractal import koch_stats

RES = os.path.join(ROOT, "results")
RD, RS, RV = os.path.join(RES, "real_solver_depth"), os.path.join(RES, "real_solver"), os.path.join(RES, "revision")
FIG = os.path.join(ROOT, "manuscript_revised", "figures")
INK, INK2, GRID, LAND = "#191919", "#666666", "#e5e5e5", "#d6d6d6"
ALPHA_COL = {0.05: "#0e3d7e", 0.1: "#1b64be", 0.2: "#338ced", 0.3: "#5ba3f0", 0.35: "#5ba3f0", 0.5: "#84b9f3"}
CAT = ["#257de0", "#f47230", "#00b894"]
GREY = "#9c9c9c"
CMAP = LinearSegmentedColormap.from_list("blue_seq", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
SITE_LAB = {"trinidad": "Trinidad", "mendocino": "Mendocino", "point_arena": "Point Arena", "salt_point": "Salt Point",
            "bodega_head": "Bodega Head", "point_reyes": "Point Reyes", "sea_ranch": "Sea Ranch", "davenport": "Davenport",
            "pigeon_point": "Pigeon Point", "monterey_pg": "Monterey Peninsula", "point_lobos": "Point Lobos",
            "bigsur": "Big Sur", "montana_de_oro": "Montaña de Oro", "palos_verdes": "Palos Verdes", "la_jolla": "La Jolla",
            "acadia_schoodic": "Schoodic", "pemaquid": "Pemaquid", "cape_elizabeth": "Cape Elizabeth",
            "otter_cliffs": "Otter Cliffs", "bold_coast": "Bold Coast"}
plt.rcParams.update({"font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False})
F = lambda x: 4 * x / (1 + x) ** 2
rd = lambda *p: list(csv.DictReader(open(os.path.join(RES, *p))))


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), dpi=300)
    plt.close(fig)
    print("saved", name)


def summary():
    return json.load(open(os.path.join(RV, "summary.json")))


def fig1():
    """Map of the Monterey Peninsula with the modelled stretches, and the wave field of one of them."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import transform as warp
    step = 6
    with rasterio.open(os.path.join(ROOT, "data", "raw", "topobathy", "monterey_pg.tif")) as src:
        z = src.read(1, out_shape=(src.height // step, src.width // step), resampling=Resampling.average, masked=True).filled(np.nan)
        b, crs = src.bounds, src.crs
    mhw = json.load(open(os.path.join(RS, "depth", "depth.json")))["monterey_pg"]["mhw"]
    dep = json.load(open(os.path.join(RS, "depth", "depth.json")))["monterey_pg"]["pieces"]
    val = json.load(open(os.path.join(RS, "validation", "sites.json")))
    ox, oy = b.left, b.bottom
    X = (np.linspace(b.left, b.right, z.shape[1]) - ox) / 1000
    Y = (np.linspace(b.top, b.bottom, z.shape[0]) - oy) / 1000
    fig = plt.figure(figsize=(7.1, 5.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.55, 1.0])
    top = gs[0].subgridspec(1, 2, width_ratios=[1.45, 1])
    a = fig.add_subplot(top[0, 0])
    sea = np.where(z < mhw, mhw - z, np.nan)
    a.set_facecolor("white")
    a.imshow(np.where(z >= mhw, 1.0, np.nan), extent=(X[0], X[-1], Y[-1], Y[0]), cmap=LinearSegmentedColormap.from_list("l", [LAND, LAND]), interpolation="nearest")
    im = a.imshow(sea, extent=(X[0], X[-1], Y[-1], Y[0]), cmap=CMAP, vmin=0, vmax=30, interpolation="nearest")
    cont = np.load(os.path.join(RES, "coast_v2", "monterey_pg_contours.npz"))["MHW"]
    a.plot((cont[:, 0] - ox) / 1000, (cont[:, 1] - oy) / 1000, color=INK, lw=0.5)
    lam = 107.37509125731872

    def box(o, d, L, y1, col, ls="-"):
        o, d = np.array(o), np.array(d)
        n = np.array([-d[1], d[0]])
        c = np.array([o, o + L * d, o + L * d + y1 * n, o + y1 * n, o])
        a.plot((c[:, 0] - ox) / 1000, (c[:, 1] - oy) / 1000, color=col, lw=1.1, ls=ls)
        return c

    d3 = next(p for p in dep if p["piece"] == 3 and p["level"] == "MHW")
    box(d3["origin"], d3["dir"], d3["chord"], 250.0, INK)
    pts = np.load(os.path.join(RS, "validation", "sites.npz"))
    for name, lab, lat, lon, off, ha in (("hopkins", "Hopkins", 36.6216, -121.9043, (-0.35, 0.75), "center"), ("asilomar", "Asilomar", val["asilomar"]["lat"], val["asilomar"]["lon"], (-0.45, 0.42), "right"),
                                         ("china_rock", "China Rock", val["china_rock"]["lat"], val["china_rock"]["lon"], (0.45, -0.35), "left")):
        x, y = warp("EPSG:4326", crs, [lon], [lat])
        col = INK if name == "hopkins" else CAT[1]
        if name != "hopkins":
            v = val[name]
            th = np.radians(v["normal_bearing"])
            n = np.array([np.sin(th), np.cos(th)])  # seaward normal (grid north ~ true north at this scale)
            d = np.array([n[1], -n[0]])
            c0 = np.array([x[0], y[0]])
            box(c0 - v["site_along_chord"] * d, d, v["chord"], 250.0, col)
        a.plot((x[0] - ox) / 1000, (y[0] - oy) / 1000, "o", ms=4, color=col, mec="white", mew=0.7, zorder=5)
        a.annotate(lab, ((x[0] - ox) / 1000, (y[0] - oy) / 1000), xytext=((x[0] - ox) / 1000 + off[0], (y[0] - oy) / 1000 + off[1]), fontsize=6.5, color=INK, ha=ha,
                   arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5), zorder=6, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
    a.set_xlim(0, X[-1]); a.set_ylim(0, Y[0]); a.set_aspect("equal")
    a.set_xlabel("easting (km)"); a.set_ylabel("northing (km)")
    a.set_title("a   Monterey Peninsula")
    cb = fig.colorbar(im, ax=a, shrink=0.8, pad=0.01, extend="max")
    cb.set_label("depth below mean high water (m)")
    # b: length-to-chord ratio of the 77 stretches by site
    c = fig.add_subplot(top[0, 1])
    st = list(csv.DictReader(open(os.path.join(RV, "stretch_table.csv"))))
    for i, s in enumerate(ORDER[::-1]):
        g = [float(r["G"]) for r in st if r["site"] == s]
        c.plot(g, [i] * len(g), "o", ms=3, color=CAT[0] if ORDER.index(s) < 15 else CAT[1], mec="white", mew=0.4)
    c.set_yticks(range(20)); c.set_yticklabels([SITE_LAB[s] for s in ORDER[::-1]], fontsize=5.5)
    c.set_xlabel("shoreline length / chord"); c.set_xlim(1, 5.2)
    c.grid(axis="x", color=GRID, lw=0.5)
    c.plot([], [], "o", ms=3, color=CAT[0], label="California"); c.plot([], [], "o", ms=3, color=CAT[1], label="Maine")
    c.legend(fontsize=5.5, loc="lower right", handletextpad=0.1)
    c.set_title("b   The 77 stretches")
    # c, d: wave field at Hopkins
    d = np.load(os.path.join(RD, "field_monterey_pg_p3.npz"))
    vmax = np.nanpercentile(np.r_[d["real_U"].ravel(), d["str_U"].ravel()], 99)
    bot = gs[1].subgridspec(1, 2)
    xl = (d["real_X"].min(), d["real_X"].max())
    yl = (min(d["real_Y"].min(), d["str_Y"].min()), max(d["real_Y"].max(), d["str_Y"].max()))
    axs = [fig.add_subplot(bot[0]), fig.add_subplot(bot[1])]
    for i, (key, lab) in enumerate((("real", "c   Mapped coastline at Hopkins"), ("str", "d   Straight reference"))):
        U, H, C = d[f"{key}_U"], d[f"{key}_H"], d[f"{key}_coast"]
        axs[i].set_facecolor(LAND)
        im = axs[i].pcolormesh(d[f"{key}_X"], d[f"{key}_Y"], U, cmap=CMAP, vmin=0, vmax=vmax, shading="auto", rasterized=True)
        cs = axs[i].contour(d[f"{key}_X"], d[f"{key}_Y"], H, levels=[5, 10], colors=INK2, linewidths=0.4)
        axs[i].clabel(cs, fmt="%d m", fontsize=5.5, inline=True, manual=[(150, 160), (90, 42)] if i == 0 else [(500, 277), (500, 131)])
        axs[i].plot(C[:, 0], C[:, 1], color=INK, lw=0.6)
        axs[i].set_aspect("equal"); axs[i].set_xlim(*xl); axs[i].set_ylim(*yl)
        axs[i].set_title(lab); axs[i].set_xlabel("along the coast (m)")
    axs[0].set_ylabel("offshore (m)"); axs[1].set_yticklabels([])
    cb = fig.colorbar(im, ax=axs, shrink=0.9, pad=0.01, extend="max")
    cb.set_label("wave amplitude / incident amplitude")
    save(fig, "fig1_map_field.png")


def fig2():
    """Reflection at the 20 sites, the shape x seabed control, and the angle of incidence."""
    S = summary()
    rows = [{k: (v if k == "site" else float(v) if v not in ("", "nan") else np.nan) for k, v in r.items()} for r in rd("real_solver_depth", "summary_depth.csv")]
    fig = plt.figure(figsize=(7.1, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1])
    a, b, c = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    y = np.arange(20)[::-1].astype(float)
    for al, off in ((0.05, 0.17), (0.2, -0.17)):
        for i, s in enumerate(ORDER):
            r = next(q for q in rows if q["site"] == s and q["alpha"] == al)
            rs, rr = 1 - r["A_str_0"], 1 - r["A_net_0"]
            a.plot([rs, rr], [y[i] + off] * 2, "-", color=ALPHA_COL[al], lw=0.8, alpha=0.6)
            a.plot(rs, y[i] + off, "o", ms=4, mfc="white", mec=ALPHA_COL[al], mew=1.0, label=f"straight, α = {al:g}" if i == 0 else None)
            a.plot(rr, y[i] + off, "o", ms=4.5, color=ALPHA_COL[al], mec="white", mew=0.5, label=f"mapped, α = {al:g}" if i == 0 else None)
    a.set_yticks(y); a.set_yticklabels([SITE_LAB[s] for s in ORDER])
    a.set_xlabel("reflected fraction of incident energy (normal incidence)")
    a.set_xlim(0, 0.9); a.grid(axis="x", color=GRID, lw=0.5)
    a.set_title("a   Reflection at each site", pad=30)
    a.legend(loc="lower center", bbox_to_anchor=(0.45, 1.03), ncol=2, fontsize=5.5, handletextpad=0.3, columnspacing=1.0)
    # b: control. Median over sites of the reflected fraction in the four cases
    al = [0.05, 0.1, 0.2, 0.3, 0.5]
    x = np.arange(len(al))
    case = (("str_prof", "straight, common profile", GREY, "white"), ("str_2d", "straight, 2-D seabed", GREY, GREY),
            ("map_prof", "mapped, common profile", CAT[0], "white"), ("map_2d", "mapped, 2-D seabed", CAT[0], CAT[0]))
    T = list(csv.DictReader(open(os.path.join(RV, "table_controls.csv"))))
    for j, (k, lab, ec, fc) in enumerate(case):
        v = [np.array([float(r[f"R_{k}"]) for r in T if float(r["alpha"]) == q]) for q in al]
        m = np.array([np.median(u) for u in v])
        lo, hi = np.array([np.percentile(u, 25) for u in v]), np.array([np.percentile(u, 75) for u in v])
        b.errorbar(x + (j - 1.5) * 0.17, m, yerr=[m - lo, hi - m], fmt="o", ms=4.2, mfc=fc, mec=ec, ecolor=ec, mew=1.0, lw=0.9, capsize=1.8, label=lab)
    b.set_xticks(x); b.set_xticklabels([f"{q:g}" for q in al]); b.set_xlabel("boundary admittance α")
    b.set_ylabel("reflected fraction"); b.set_ylim(0, 0.9); b.grid(axis="y", color=GRID, lw=0.5)
    b.legend(fontsize=5.5, loc="upper right", handletextpad=0.2)
    b.set_title("b   Shape against seabed")
    # c: ratio by angle, ratio of site means
    th = [-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0]
    B = {}
    from analyze_depth import load
    for r in load(""):
        if r["geom"] in ("MHW", "STR_MHW"):
            B[(r["site"], int(r["piece"]), r["geom"], r["theta"], r["alpha"])] = r
    ks = sorted({(k[0], k[1]) for k in B})
    for q in (0.05, 0.1, 0.2, 0.5):
        M = np.empty((20, len(th)))
        for j, t in enumerate(th):
            for i, s in enumerate(ORDER):
                n = [1 - (B[(*k, "MHW", t, q)]["A_cell"] * B[(*k, "MHW", t, q)]["P"] - B[(*k, "STR_MHW", t, q)]["A_cell"] * (B[(*k, "MHW", t, q)]["P"] - B[(*k, "MHW", t, q)]["chord"])) / B[(*k, "MHW", t, q)]["chord"] for k in ks if k[0] == s]
                M[i, j] = np.mean(n) / np.mean([1 - B[(*k, "STR_MHW", t, q)]["A_cell"] for k in ks if k[0] == s])
        c.fill_between(th, np.percentile(M, 25, axis=0), np.percentile(M, 75, axis=0), color=ALPHA_COL[q], alpha=0.12, lw=0)
        c.plot(th, np.median(M, axis=0), "-o", ms=2.5, color=ALPHA_COL[q], lw=1.3)
        print(f"  ratio by angle a={q}", np.round(np.median(M, axis=0), 3))
    lab_y = {0.05: 0.535, 0.1: 0.45, 0.5: 0.375, 0.2: 0.30}  # in the order of the lines at 45 degrees
    for q in lab_y:
        c.text(47.5, lab_y[q], f"α = {q:g}", va="center", fontsize=6, color=INK)
    c.axhline(1, color=INK2, lw=0.6)
    c.set_xlim(-48, 66); c.set_ylim(0, 1.05); c.set_xticks(th)
    c.set_xlabel("angle of incidence at the offshore depth (°)"); c.set_ylabel("mapped / straight reflection")
    c.grid(axis="y", color=GRID, lw=0.5)
    c.set_title("c   Angle of incidence")
    save(fig, "fig2_reflection.png")


def cols(name):
    r = rd(f"sweep_{name}.csv")
    return {k: np.array([float(x[k]) if x[k] not in ("",) and k not in ("family", "orient") else x[k] for x in r]) for k in r[0]}


def fig3():
    """The length law on idealised and on mapped coasts."""
    sub, rnd = cols("sub"), cols("rand")
    st = list(csv.DictReader(open(os.path.join(RV, "stretch_table.csv"))))
    fig = plt.figure(figsize=(7.1, 4.7), constrained_layout=True)
    gs = fig.add_gridspec(2, 6)
    a, b, c = (fig.add_subplot(gs[0, 2 * i:2 * i + 2]) for i in range(3))
    d, e = fig.add_subplot(gs[1, :3]), fig.add_subplot(gs[1, 3:])
    col = {0.05: "#0e3d7e", 0.1: "#1757ac", 0.2: "#2370cd", 0.35: "#519ced", 0.5: "#9dc8f7"}
    m0 = (sub["kL"] == 0.3) & (sub["n"] == 5) & (sub["orient"] == "land")
    Dg = np.linspace(1.0, 1.56, 200)
    Gg = np.array([koch_stats(D, 5)["G"] for D in Dg])
    for q in sorted(col):
        m = m0 & (sub["alpha"] == q)
        a.plot(Dg, F(q * Gg), color=col[q], lw=1)
        a.plot(sub["D"][m], sub["A_surf"][m], "o", color=col[q], ms=3.2, mec="white", mew=0.4, label=f"α = {q:g}")
        m = sub["alpha"] == q
        b.plot(q * sub["G"][m], sub["A_surf"][m], "o", color=col[q], ms=2.2, alpha=0.8, mew=0)
    a.set_xlabel("fractal dimension D"); a.set_ylabel("absorbed fraction"); a.set_ylim(0, 1.04)
    a.legend(fontsize=5.5, loc="lower right", handletextpad=0.2); a.set_title("a   Koch coasts, kL = 0.3")
    b.plot(rnd["alpha"] * rnd["G"], rnd["A_surf"], "x", color=INK, ms=2.5, mew=0.5, label="random coasts")
    xx = np.logspace(-2, 1.5, 300)
    b.plot(xx, F(xx), "-", color=INK2, lw=0.8, label="equation (1)")
    b.set_xscale("log"); b.set_xlabel("αG"); b.set_ylabel("absorbed fraction"); b.legend(fontsize=5.5, loc="lower center")
    b.set_title("b   880 idealised solutions")
    err = np.abs(sub["A_surf"] - sub["A_theory"])
    k = (err > 1e-7) & (sub["D"] > 1)
    for (kL, mk), cc in zip(((0.1, "o"), (0.3, "s"), (1.0, "^")), CAT):
        m = k & (sub["kL"] == kL)
        c.plot(sub["kaLp"][m], err[m], mk, color=cc, ms=2.4, mew=0, alpha=0.85, label=f"kL = {kL:g}")
    c.axhline(0.002, color=INK2, lw=0.6, ls=":"); c.axvline(0.1, color=INK2, lw=0.6, ls=":")
    c.set_xscale("log"); c.set_yscale("log"); c.set_xlabel("screening number $kαL_p$"); c.set_ylabel("|solution − equation (1)|")
    c.legend(fontsize=5.5, loc="upper left", handletextpad=0.1); c.set_title("c   Error of the law")
    G = np.array([float(r["G"]) for r in st])
    gg = np.linspace(1, 5.2, 100)
    for q in (0.05, 0.2):
        v = np.array([(1 - float(r[f"Rnet_spread_{q:g}"])) / (1 - float(r[f"Rstr_spread_{q:g}"])) for r in st])
        d.plot(G, v, "o", ms=3.4, color=ALPHA_COL[q], mec="white", mew=0.5, label=f"solver, α = {q:g}")
        d.plot(gg, F(q * gg) / F(q), "--", color=ALPHA_COL[q], lw=1, label=f"$F(αG)/F(α)$, α = {q:g}")
    d.axhline(1, color=INK2, lw=0.6); d.set_xlabel("G, shoreline length / chord of the stretch"); d.set_ylabel("absorption gain over straight coast")
    d.legend(fontsize=5.5, loc="upper right", ncol=2, columnspacing=1.0); d.set_ylim(0.9, 6.2); d.set_title("d   Mapped coasts, gain")
    R, L = np.array([float(r["Rnet_spread_0.3"]) for r in st]), 1 - F(0.3 * G)
    e.plot([0, 0.32], [0, 0.32], "-", color=INK2, lw=0.7)
    e.plot(L, R, "o", ms=3.4, color=CAT[0], mec="white", mew=0.5)
    w = int(np.argmax(R - L))
    e.plot(L[w], R[w], "o", ms=4.4, color=CAT[1], mec="white", mew=0.5)
    e.annotate("Schoodic, stretch 3\n(section depth 2.3 m)", (L[w], R[w]), xytext=(0.075, 0.285), fontsize=5.5, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    e.text(0.262, 0.238, "equality", fontsize=5.5, color=INK2, rotation=38, rotation_mode="anchor")
    e.set_xlabel("reflected fraction from equation (1), α = 0.3"); e.set_ylabel("reflected fraction from the solver")
    e.set_xlim(0, 0.32); e.set_ylim(0, 0.32); e.set_title("e   Mapped coasts, reflection")
    for ax in (a, b, c, d, e):
        ax.grid(color=GRID, lw=0.5)
    save(fig, "fig3_length_law.png")


def fig4():
    """Field comparison on the Monterey Peninsula."""
    S = summary()["field"]
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.9), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1.15]))
    a, b = ax
    V = {}
    for r in rd("real_solver_depth", "validation.csv"):
        V[(r["site"], r["geom"], float(r["theta"]), float(r["alpha"]))] = (float(r["A_cell"]), float(r["P"]), float(r["chord"]))
    al = sorted({k[3] for k in V})
    th = [-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0]
    cw = np.cos(np.radians(th))
    n0 = S["net_extra0"]
    a.axvspan(*n0["range"], color=GRID, lw=0); a.axvline(n0["alpha"], color=INK2, lw=0.6)
    for s, col, lab in (("hopkins", GREY, "Hopkins (calibration)"), ("china_rock", CAT[0], "China Rock"), ("asilomar", CAT[1], "Asilomar")):
        rr, rs = [], []
        for q in al:
            m, t = [V[(s, "real", x, q)] for x in th], [V[(s, "straight", x, q)] for x in th]
            rr.append(1 - np.average([(u[0] * u[1] - v[0] * (u[1] - u[2])) / u[2] for u, v in zip(m, t)], weights=cw))
            rs.append(1 - np.average([v[0] for v in t], weights=cw))
        a.plot(al, rr, "-", color=col, lw=1.4, label=lab); a.plot(al, rs, "--", color=col, lw=0.8)
    a.plot([n0["alpha"]], [0.08], "s", color=INK, ms=4, zorder=5)
    a.text(0.335, 0.33, "dashed, straight coasts", fontsize=5.5, color=INK2)
    a.set_xlabel("boundary admittance α"); a.set_ylabel("reflected fraction"); a.set_xlim(0.15, 0.5); a.set_ylim(0, 0.6)
    a.grid(color=GRID, lw=0.5); a.legend(fontsize=5.5, loc="upper right"); a.set_title("a   Calibration at Hopkins")
    # b: predictions at the two other sites
    items = [("measured by wave buoys", None, INK, "s"), ("mapped, stretch estimate", "net_extra0", CAT[0], "o"), ("mapped, whole period", "cell_extra0", CAT[0], "D"), ("mapped, flux through the stretch", "direct_extra0", CAT[0], "s"),
             ("straight, calibrated on its own", "straight_extra0", GREY, "o"), ("straight, same α as mapped", "same", GREY, "D")]
    y0 = {"asilomar": 7.2, "china_rock": 0.0}
    ticks, labs = [], []
    val = json.load(open(os.path.join(RD, "validation.json")))["spread"]
    for s, lab in (("asilomar", "Asilomar"), ("china_rock", "China Rock")):
        for j, (l, k, col, mk) in enumerate(items):
            y = y0[s] + (len(items) - 1 - j)
            if k is None:
                b.plot(dict(asilomar=[3, 5], china_rock=[3, 6])[s], [y, y], "-", color=col, lw=3.5, solid_capstyle="butt")   # Collins et al. 2024, Fig. 7a
            elif k == "same":
                b.plot(100 * val[s]["R_straight"], y, mk, color=col, ms=4.5, mec="white", mew=0.5)
            else:
                m, lo, hi = np.array(S[k][s]) * 100
                b.plot([lo, hi], [y, y], "-", color=col, lw=1.4); b.plot(m, y, mk, color=col, ms=4.5, mec="white", mew=0.5)
            ticks.append(y); labs.append(l)
        b.text(32.6, y0[s] + len(items) - 0.75, lab, fontsize=7, fontweight="bold", color=INK, ha="right", va="center")
    b.set_yticks(ticks); b.set_yticklabels(labs, fontsize=5.8); b.axvline(0, color=INK2, lw=0.6); b.set_xlim(-2, 33); b.set_ylim(-0.7, 13.2)
    b.set_xlabel("reflected energy (%)"); b.grid(axis="x", color=GRID, lw=0.5); b.set_title("b   Comparison at two other sites")
    save(fig, "fig4_field.png")


def fig5():
    """Static 1 m rise in water level."""
    rows = rd("real_solver_depth", "summary_depth.csv")
    al_ = rd("coast_v2", "all_sites.csv")
    lev = lambda t: {r["site"]: float(r["G_4_16"]) for r in al_ if r["level_tag"] == t}
    g0, g1 = lev("MHW"), lev("MHW+1")
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.1), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.15, 1]))
    y = np.arange(20)[::-1].astype(float)
    for al, off in ((0.05, 0.15), (0.2, -0.15)):
        d = np.array([100 * float(next(r for r in rows if r["site"] == s and float(r["alpha"]) == al)["dA_spread"]) for s in ORDER])
        ax[0].plot(d, y + off, "o", ms=4, color=ALPHA_COL[al], mec="white", mew=0.6, label=f"α = {al:g}")
        x = np.array([100 * (g1[s] / g0[s] - 1) for s in ORDER])
        ax[1].plot(x, d, "o", ms=4, color=ALPHA_COL[al], mec="white", mew=0.6, label=f"α = {al:g}")
        if al == 0.05:
            for s in ("pemaquid",):
                i = ORDER.index(s)
                ax[1].annotate(SITE_LAB[s], (x[i], d[i]), xytext=(4, 4), textcoords="offset points", fontsize=5.5, color=INK)
    ax[0].axvline(0, color=INK2, lw=0.6); ax[0].set_yticks(y); ax[0].set_yticklabels([SITE_LAB[s] for s in ORDER], fontsize=5.5)
    ax[0].set_xlabel("change in absorbed fraction (percentage points)"); ax[0].grid(axis="x", color=GRID, lw=0.5)
    ax[0].legend(fontsize=6, loc="upper left"); ax[0].set_title("a   Water level raised by 1 m")
    ax[1].axhline(0, color=INK2, lw=0.6); ax[1].axvline(0, color=INK2, lw=0.6)
    ax[1].set_xlabel("change in perimeter gain, 4 to 16 m (%)"); ax[1].set_ylabel("change in absorbed fraction (points)")
    ax[1].grid(color=GRID, lw=0.5); ax[1].legend(fontsize=6, loc="lower center"); ax[1].set_title("b   Smoothing against absorption")
    save(fig, "fig5_water_level.png")


def ed2():
    """Koch wave fields and convergence (cached solutions of the original Fig. 1)."""
    Z = np.load(os.path.join(RES, "fig1_cache.npz"))
    q = rd("convergence_koch.csv")
    p, A, Af = np.array([int(r["p"]) for r in q]), np.array([float(r["A_surf"]) for r in q]), np.array([float(r["A_flux"]) for r in q])
    fig = plt.figure(figsize=(7.1, 2.1), constrained_layout=True)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.05])
    e = Z["ext"]
    ax = [fig.add_subplot(gs[0, i]) for i in range(4)]
    for i, D in enumerate((1.1, 4 / 3, 1.5)):
        im = ax[i].imshow(Z[f"Z{i}"], origin="lower", extent=tuple(e), cmap=CMAP, vmin=0, vmax=2, interpolation="bilinear")
        c = Z[f"pts{i}"]
        ax[i].fill(np.r_[c[:, 0], 1, 0], np.r_[c[:, 1], e[2] - 0.1, e[2] - 0.1], color=LAND, lw=0); ax[i].plot(c[:, 0], c[:, 1], color=INK, lw=0.4)
        ax[i].set_xlim(0, 1); ax[i].set_ylim(e[2], e[3]); ax[i].set_xticks([0, 0.5, 1]); ax[i].set_xlabel("x / L")
        ax[i].set_title(f"{'abc'[i]}   D = {('1.10', '4/3', '1.50')[i]}", fontsize=7); ax[i].text(0.02, 0.03, f"absorbs {float(Z[f'A{i}']):.2f}", transform=ax[i].transAxes, fontsize=6, color=INK)
        if i:
            ax[i].set_yticklabels([])
    ax[0].set_ylabel("y / L")
    cb = fig.colorbar(im, ax=ax[:3], shrink=0.7, pad=0.01, extend="max"); cb.set_label("|η| / incident")
    ax[3].semilogy(p[:-1], np.abs(A[:-1] - A[-1]), "o-", color=CAT[0], ms=3.5, lw=1, label="difference from p = 7")
    ax[3].semilogy(p, np.maximum(np.abs(A - Af), 1e-16), "s--", color=CAT[1], ms=3, lw=0.8, label="energy balance")
    ax[3].set_xlabel("polynomial order p"); ax[3].set_ylabel("error in absorbed fraction"); ax[3].grid(color=GRID, lw=0.5)
    ax[3].legend(fontsize=5.5, loc="upper right"); ax[3].set_title("d   Convergence", fontsize=7); ax[3].set_box_aspect(1.02)
    save(fig, "ed_fig2_koch.png")


def ed5():
    V = rd("real_solver_depth", "verification.csv")
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.3), constrained_layout=True)
    for k, (test, title) in enumerate((("flat", "a   Flat bed"), ("slope", "b   Sloping bed"))):
        for al in (0.05, 0.2, 0.5):
            v = [r for r in V if r["test"] == test and float(r["alpha"]) == al]
            t = [float(r["theta"]) for r in v]
            ax[k].plot(t, [float(r["ref"]) for r in v], "-", color=ALPHA_COL[al], lw=1)
            ax[k].plot(t, [float(r["A"]) for r in v], "o", color=ALPHA_COL[al], ms=3, mec="white", mew=0.4, label=f"α = {al:g}")
        err = max(abs(float(r["A"]) - float(r["ref"])) for r in V if r["test"] == test)
        ax[k].set_title(title); ax[k].set_xlabel("angle of incidence (°)"); ax[k].grid(color=GRID, lw=0.5)
        ax[k].text(0.03, 0.74, f"largest difference {err:.1e}", transform=ax[k].transAxes, fontsize=5.5, color=INK2)
    ax[0].set_ylabel("absorbed fraction"); ax[0].legend(fontsize=5.5, loc="center right", bbox_to_anchor=(1.0, 0.3))
    base, p5, bal = {}, {}, []
    for s in ORDER:
        for tag, D in (("", base), ("_p5", p5)):
            for r in rd("real_solver_depth", f"solve_{s}{tag}.csv"):
                D[(s, r["piece"], r["geom"], r["theta"], r["alpha"])] = float(r["A_cell"])
                if not tag:
                    bal.append(abs(float(r["A_cell"]) - float(r["A_flux"])))
    d = np.array([abs(p5[k] - base[k]) for k in p5])
    for a, v, c, x, t in ((ax[2], np.array(bal), CAT[0], "log$_{10}$ energy-balance residual", "c   Energy balance"), (ax[3], d, CAT[1], "log$_{10}$ |A(p = 5) − A(p = 4)|", "d   Order 4 and 5")):
        a.hist(np.log10(np.maximum(v, 1e-12)), bins=35, color=c, edgecolor="white", lw=0.3)
        a.set_xlabel(x); a.set_ylabel("solutions"); a.set_title(t); a.grid(axis="y", color=GRID, lw=0.5); a.set_axisbelow(True)
        a.text(0.03, 0.95, f"n = {len(v):,}", transform=a.transAxes, fontsize=5.5, color=INK2, va="top")
    print("  balance", len(bal), np.median(bal), np.max(bal), (np.array(bal) > 1e-3).sum(), "| p4-p5", len(d), np.median(d), d.max())
    save(fig, "ed_fig5_verification.png")


def ed3():
    r = cols("super")
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True, constrained_layout=True)
    n = int(r["n"][0])
    for i, kL in enumerate(sorted(set(r["kL"]))):
        for al in sorted(set(r["alpha"])):
            m = (r["kL"] == kL) & (r["alpha"] == al)
            o = np.argsort(r["D"][m])
            ax[i].plot(r["D"][m][o], r["A_surf"][m][o], "o-", color=ALPHA_COL[al], ms=3, lw=0.8, mec="white", mew=0.4, label=f"α = {al:g}")
            D = 1 / (1 - np.log(1 / al) / (n * np.log(4)))
            if D < 1.55:
                ax[i].axvline(D, color=ALPHA_COL[al], lw=0.6, ls=":")
        ax[i].set_title(f"{'abc'[i]}   kL = {kL:g}"); ax[i].set_xlabel("fractal dimension D"); ax[i].grid(color=GRID, lw=0.5)
    ax[0].set_ylabel("absorbed fraction"); ax[0].legend(fontsize=5.5, loc="lower right")
    save(fig, "ed_fig3_large_bays.png")


def ed1():
    """Three definitions of the reflected fraction, and wider padding."""
    S = summary()
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), constrained_layout=True)
    al = [0.05, 0.1, 0.2, 0.3, 0.5]
    lab = {"net": "stretch estimate", "direct": "flux through the stretch", "cell": "whole period"}
    for (k, l), c, mk in zip(lab.items(), CAT, "osD"):
        ax[0].plot(range(5), [S["baseline"][f"{a:g}"]["normal"][f"ratio_{k}"] for a in al], mk + "-", color=c, ms=4, lw=1, mec="white", mew=0.4, label=l)
    ax[0].set_xticks(range(5)); ax[0].set_xticklabels([f"{a:g}" for a in al]); ax[0].set_xlabel("boundary admittance α"); ax[0].set_ylabel("mapped / straight reflection")
    ax[0].set_ylim(0, 0.8); ax[0].legend(fontsize=5.5, loc="lower left"); ax[0].set_title("a   Three definitions")
    P = S["padding"]
    for i, a in enumerate((0.05, 0.3)):
        for (k, l), c, mk in zip(lab.items(), CAT, "osD"):
            ax[1 + i].plot(P["P_over_L"], P[f"a{a:g}_t0"][k]["ratio"], mk + "-", color=c, ms=4, lw=1, mec="white", mew=0.4)
            ax[1 + i].plot(P["P_over_L"], P[f"a{a:g}_t30"][k]["ratio"], mk + "--", color=c, ms=3, lw=0.8, mfc="white")
        ax[1 + i].set_xlabel("period / chord (median)"); ax[1 + i].set_title(f"{'bc'[i]}   Wider padding, α = {a:g}"); ax[1 + i].set_ylim(0, 0.8)
    ax[1].text(0.04, 0.05, "solid 0°, dashed 30°", transform=ax[1].transAxes, fontsize=5.5, color=INK2)
    for x in ax:
        x.grid(color=GRID, lw=0.5)
    save(fig, "ed_fig1_definitions.png")


def ed4():
    """Length ratios by region and the conditional global scenario."""
    S = summary()["global"]
    reg = {}
    for f in ("us", "norway"):
        for r in rd("length_ratio", f"{f}.csv"):
            reg.setdefault(r["region"], []).append(float(r["G"]))
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), constrained_layout=True)
    bins = np.linspace(1, 6, 21)
    for (n, G), c in zip(reg.items(), (CAT[0], CAT[1], CAT[2])):
        ax[0].hist(np.clip(G, 1, 5.99), bins=bins, histtype="step", lw=1.4, color=c, density=True, label=f"{n}, n = {len(G)}, median {np.median(G):.1f}")
    ax[0].set_xlabel("shoreline length / chord (800 m stretches)"); ax[0].set_ylabel("density"); ax[0].legend(fontsize=5.5); ax[0].set_title("a   Three regions")
    items = [("all", "baseline"), ("site_blocks", "resampling whole sites"), ("without_California", "without California"), ("without_Maine", "without Maine"), ("without_Norway", "without Norway"),
             ("cell_calibration", "whole-period calibration"), ("alpha_0p1_0p5", "α from 0.1 to 0.5")]
    for i, (k, l) in enumerate(items):
        lo, m, hi = S[k]["dP"]
        y = len(items) - 1 - i
        ax[1].plot([lo, hi], [y, y], "-", color=CAT[0], lw=1.6); ax[1].plot(m, y, "o", color=CAT[0], ms=4.5, mec="white", mew=0.5)
    ax[1].set_yticks(range(len(items))); ax[1].set_yticklabels([l for _, l in items[::-1]], fontsize=6)
    ax[1].set_xlim(0, 0.4); ax[1].set_xlabel("reflected power, straight minus mapped (TW)"); ax[1].set_title("b   Conditional global scenario")
    for x in ax:
        x.grid(color=GRID, lw=0.5)
    save(fig, "ed_fig4_scenario.png")


if __name__ == "__main__":
    for n in sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4", "fig5", "ed1", "ed2", "ed3", "ed4", "ed5"]:
        globals()[n]()
