"""Analysis of the mild-slope runs (solve_depth.py): real coastline + real seabed + wave angles.

usage: python -P -E analyze_depth.py [--tag=name]
Metrics per piece, level (MHW, MHW+1), angle theta (at the offshore depth h0) and alpha:
  A_str  = absorbed fraction of a straight coast with the piece's own cross-shore depth profile (same h0, P)
  A_net  = absorption per unit chord of the real piece: (A_cell P - A_str (P - L)) / L, i.e. the whole-cell
           absorption with the padding's straight-coast share removed
  gain   = A_net / A_str
Angle averages: 'normal' (theta = 0); 'spread' (cos-weighted mean over -45..45 deg, a broad directional
spread); 'climate' (buoy MWD climate, power-weighted, refracted from deep water to h0 over straight parallel
contours; pieces receiving < 20% of the site's onshore-directed power are flagged sheltered and left out).
Writes ../results/real_solver_depth/summary_depth[_tag].csv, gains_depth[_tag].png.
"""
import os, sys, csv, glob, json
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(HERE, "..", "results", "real_solver_depth")
RS = os.path.join(HERE, "..", "results", "real_solver")
ORDER = ["trinidad", "mendocino", "point_arena", "salt_point", "bodega_head", "point_reyes", "sea_ranch",
         "davenport", "pigeon_point", "monterey_pg", "point_lobos", "bigsur", "montana_de_oro", "palos_verdes",
         "la_jolla", "acadia_schoodic", "pemaquid", "cape_elizabeth", "otter_cliffs", "bold_coast"]
G = 9.81
SHELTER = 0.2


def wavenumber(T, h):
    w = 2 * np.pi / T
    y = w * w * h / G
    kh = y / np.tanh(y ** 0.75) ** (2.0 / 3.0)
    for _ in range(40):
        t = np.tanh(kh)
        kh = kh - (kh * t - y) / (t + kh * (1 - t * t))
    return kh / h


def wrap(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def load(tag):
    rows = []
    for f in glob.glob(os.path.join(RD, "solve_*.csv")):
        base = os.path.basename(f)[len("solve_"):-len(".csv")]
        if base not in [f"{s}_{tag}" if tag else s for s in ORDER]:
            continue
        rows += list(csv.DictReader(open(f)))
    for r in rows:
        for k in list(r):
            if k not in ("site", "geom"):
                try:
                    r[k] = float(r[k])
                except (TypeError, ValueError):
                    pass
    return rows


def climate_weights(clim, bearing, h0):
    """Angles theta0 at depth h0 and their onshore power weights for a piece with seaward normal 'bearing'."""
    c = np.array(clim["centres"])
    W = np.array(clim["weight"])
    T = np.array([np.nan if t is None else t for t in clim["T"]])
    th_deep = wrap(bearing - c)
    ok = (np.abs(th_deep) < 90) & (W > 0) & np.isfinite(T)
    flux = np.where(ok, W * np.cos(np.radians(th_deep)), 0.0)
    onshore = flux.sum()
    s0 = np.zeros_like(th_deep)
    s0[ok] = np.sin(np.radians(th_deep[ok])) * np.tanh(wavenumber(T[ok], h0) * h0)
    th0 = np.degrees(np.arcsin(np.clip(s0, -1, 1)))
    return th0[ok], flux[ok], onshore


def main():
    tag = next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--tag=")), "")
    rows = load(tag)
    if not rows:
        print("no results")
        return
    bal = np.array([abs(r["A_cell"] - r["A_flux"]) for r in rows])
    print(f"{len(rows)} solves; energy balance max {bal.max():.1e}, median {np.median(bal):.1e}; "
          f"> 1e-3: {np.sum(bal > 1e-3)}")
    R = {(r["site"], int(r["piece"]), r["geom"], r["theta"], r["alpha"]): r for r in rows}
    clim = json.load(open(os.path.join(RD, "wave_directions.json")))
    sites = [s for s in ORDER if any(k[0] == s for k in R)]
    alphas = sorted(set(k[4] for k in R))
    thetas = sorted(set(k[3] for k in R if k[2] == "MHW"))
    out, piece_rows = [], []
    n_shelter = 0
    for s in sites:
        pieces = sorted(set(k[1] for k in R if k[0] == s))
        for p in pieces:
            for lev in ("MHW", "MHW+1"):
                if not all((s, p, g, th, a) in R for g in (lev, "STR_" + lev) for th in thetas for a in alphas):
                    continue
                r0 = R[(s, p, lev, 0.0, alphas[0])]
                th0, wcl, onshore = climate_weights(clim[s], r0["normal_bearing"], r0["h0"])
                sheltered = onshore < SHELTER
                for a in alphas:
                    An, As, Ap = [], [], []
                    for th in thetas:
                        rr, st = R[(s, p, lev, th, a)], R[(s, p, "STR_" + lev, th, a)]
                        P, L = rr["P"], rr["chord"]
                        An.append((rr["A_cell"] * P - st["A_cell"] * (P - L)) / L)
                        As.append(st["A_cell"])
                        Ap.append(rr["A_piece"])
                    An, As, Ap = map(np.array, (An, As, Ap))
                    cw = np.cos(np.radians(thetas))
                    rec = dict(site=s, piece=p, level=lev, alpha=a, h0=r0["h0"], lam0=r0["lam0"], onshore=onshore,
                               sheltered=sheltered, clim_beyond45=float(wcl[np.abs(th0) > 45].sum() / max(wcl.sum(), 1e-12)),
                               A_net_0=An[thetas.index(0.0)], A_str_0=As[thetas.index(0.0)], A_piece_0=Ap[thetas.index(0.0)],
                               A_net_spread=float((cw * An).sum() / cw.sum()), A_str_spread=float((cw * As).sum() / cw.sum()))
                    if wcl.sum() > 0 and not sheltered:
                        tc = np.clip(th0, min(thetas), max(thetas))
                        rec["A_net_clim"] = float((wcl * np.interp(tc, thetas, An)).sum() / wcl.sum())
                        rec["A_str_clim"] = float((wcl * np.interp(tc, thetas, As)).sum() / wcl.sum())
                        rec["theta_clim_mean"] = float((wcl * th0).sum() / wcl.sum())
                    else:
                        rec["A_net_clim"] = rec["A_str_clim"] = rec["theta_clim_mean"] = np.nan
                    for th, x, y in zip(thetas, An, As):
                        rec[f"gain_th{th:+.0f}"] = x / y
                    # scale split at normal incidence (smoothed MHW)
                    ks = (s, p, "MHWsmooth", 0.0, a)
                    if lev == "MHW" and ks in R:
                        rr = R[ks]
                        rec["A_net_smooth_0"] = (rr["A_cell"] * rr["P"] - rec["A_str_0"] * (rr["P"] - rr["chord"])) / rr["chord"]
                    piece_rows.append(rec)
                if sheltered and lev == "MHW":
                    n_shelter += 1
    print(f"pieces flagged sheltered from the buoy climate (< {SHELTER:.0%} onshore power): {n_shelter}")

    def site_mean(key, s, lev, a):
        v = [r[key] for r in piece_rows if r["site"] == s and r["level"] == lev and r["alpha"] == a and key in r]
        v = [x for x in v if np.isfinite(x)]
        return float(np.mean(v)) if v else np.nan

    def paired(key, s, a):
        d = []
        for r in piece_rows:
            if r["site"] == s and r["level"] == "MHW" and r["alpha"] == a:
                r1 = next((q for q in piece_rows if q["site"] == s and q["piece"] == r["piece"] and q["level"] == "MHW+1" and q["alpha"] == a), None)
                if r1 is not None and np.isfinite(r[key]) and np.isfinite(r1[key]):
                    d.append(r1[key] - r[key])
        return float(np.mean(d)) if d else np.nan

    for s in sites:
        for a in alphas:
            o = dict(site=s, alpha=a)
            for m in ("0", "spread", "clim"):
                o[f"A_net_{m}"] = site_mean(f"A_net_{m}", s, "MHW", a)
                o[f"A_str_{m}"] = site_mean(f"A_str_{m}", s, "MHW", a)
                o[f"gain_{m}"] = o[f"A_net_{m}"] / o[f"A_str_{m}"]
                o[f"dA_{m}"] = paired(f"A_net_{m}", s, a)
            o["A_net_smooth_0"] = site_mean("A_net_smooth_0", s, "MHW", a)
            o["h0"] = site_mean("h0", s, "MHW", a)
            for th in thetas:
                o[f"gain_th{th:+.0f}"] = site_mean(f"gain_th{th:+.0f}", s, "MHW", a)
            out.append(o)
    name = f"summary_depth{'_' + tag if tag else ''}.csv"
    with open(os.path.join(RD, name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    with open(os.path.join(RD, f"pieces_depth{'_' + tag if tag else ''}.csv"), "w", newline="") as fh:
        keys = sorted(set().union(*[r.keys() for r in piece_rows]), key=lambda k: list(piece_rows[0].keys()).index(k) if k in piece_rows[0] else 999)
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(piece_rows)

    # constant-depth reference (Step 4), same metric
    cd = constant_depth()
    print(f"\nSites: {len(sites)}  pieces: {len(set((r['site'], r['piece']) for r in piece_rows))}  angles: {thetas}")
    print("Median over sites (IQR) of the site-mean values:")
    for a in alphas:
        o = [r for r in out if r["alpha"] == a]
        line = f"  alpha={a:4.2f}"
        for m, lab in (("0", "normal"), ("spread", "spread"), ("clim", "climate")):
            g = np.array([r[f"gain_{m}"] for r in o])
            An = np.array([r[f"A_net_{m}"] for r in o])
            As = np.array([r[f"A_str_{m}"] for r in o])
            g, An, As = g[np.isfinite(g)], An[np.isfinite(An)], As[np.isfinite(As)]
            line += (f" | {lab}: A_str {np.median(As):.3f} A_real {np.median(An):.3f} gain x{np.median(g):.2f} "
                     f"({np.percentile(g, 25):.2f}-{np.percentile(g, 75):.2f}, min {g.min():.2f}, n={len(g)})")
        if a in cd:
            line += f" | constant depth (Step 4): gain x{np.median(cd[a]):.2f}"
        print(line)
    print("\nSea-level rise: change in A_net per 1 m (site means), median, sites negative, Wilcoxon p:")
    for a in alphas:
        o = [r for r in out if r["alpha"] == a]
        line = f"  alpha={a:4.2f}"
        for m in ("0", "spread", "clim"):
            d = np.array([r[f"dA_{m}"] for r in o])
            d = d[np.isfinite(d)]
            nneg = int(np.sum(d < 0))
            p = stats.wilcoxon(d).pvalue if len(d) > 5 else np.nan
            line += f" | {m}: {np.median(d):+.4f} ({nneg}/{len(d)} neg, p={p:.2g})"
        print(line)
    print("\nScale split at normal incidence (MHW smoothed < 8 m), median over sites:")
    for a in alphas:
        o = [r for r in out if r["alpha"] == a]
        sm = np.array([r["A_net_smooth_0"] for r in o])
        An = np.array([r["A_net_0"] for r in o])
        As = np.array([r["A_str_0"] for r in o])
        print(f"  alpha={a:4.2f}: straight {np.median(As):.3f}  smoothed {np.nanmedian(sm):.3f}  full {np.median(An):.3f}  "
              f"-> share of the excess from features < 8 m: {np.nanmedian((An - sm) / (An - As)):.0%}")
    print("\nGain by angle (median over sites, alpha 0.05 / 0.2):")
    for th in thetas:
        g1 = np.median([r[f"gain_th{th:+.0f}"] for r in out if r["alpha"] == alphas[0]])
        g2 = np.median([r[f"gain_th{th:+.0f}"] for r in out if r["alpha"] == 0.2]) if 0.2 in alphas else np.nan
        print(f"  theta={th:+5.0f}: x{g1:.2f} / x{g2:.2f}")
    figure(out, alphas, thetas, cd, tag)


def constant_depth():
    """Step 4 constant-depth gains with the same A_net metric (whole cell minus straight padding)."""
    meta = json.load(open(os.path.join(RS, "pieces", "pieces.json")))
    res = {}
    per = {}
    for f in glob.glob(os.path.join(RS, "solve_*.csv")):
        if "_test" in os.path.basename(f) or "_p5" in os.path.basename(f):
            continue
        for r in csv.DictReader(open(f)):
            if r["level"] != "MHW":
                continue
            s, p, a = r["site"], int(r["piece"]), float(r["alpha"])
            info = next(i for i in meta[s]["pieces"] if i["piece"] == p and i["level"] == "MHW")
            A0 = 4 * a / (1 + a) ** 2
            P, L = info["period"], info["chord"]
            An = (float(r["A_surf"]) * P - A0 * (P - L)) / L
            per.setdefault((s, a), []).append(An / A0)
    for (s, a), v in per.items():
        res.setdefault(a, []).append(np.mean(v))
    return res


def figure(out, alphas, thetas, cd, tag):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    x = np.arange(len(alphas))
    for i, (key, lab, c) in enumerate((("cd", "constant depth, normal incidence", "0.6"), ("0", "real seabed, normal incidence", "tab:blue"),
                                       ("spread", "real seabed, ±45° spread", "tab:green"), ("clim", "real seabed, buoy wave climate", "tab:red"))):
        med, lo, hi = [], [], []
        for a in alphas:
            g = np.array(cd.get(a, [np.nan])) if key == "cd" else np.array([r[f"gain_{key}"] for r in out if r["alpha"] == a])
            g = g[np.isfinite(g)]
            med.append(np.median(g) if len(g) else np.nan)
            lo.append(np.percentile(g, 25) if len(g) else np.nan)
            hi.append(np.percentile(g, 75) if len(g) else np.nan)
        med, lo, hi = map(np.array, (med, lo, hi))
        ax[0].errorbar(x + (i - 1.5) * 0.12, med, yerr=[med - lo, hi - med], fmt="o", color=c, capsize=3, label=lab)
    ax[0].axhline(1, color="k", lw=0.7)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([f"α = {a:g}" for a in alphas])
    ax[0].set_ylabel("absorption gain over a straight coast (median, IQR over sites)")
    ax[0].legend(fontsize=7)
    ax[0].set_title("Real rocky-coast geometry vs straight coast")
    for a, c in zip(alphas, plt.cm.viridis(np.linspace(0, 0.9, len(alphas)))):
        g = np.array([[r[f"gain_th{th:+.0f}"] for th in thetas] for r in out if r["alpha"] == a])
        ax[1].plot(thetas, np.median(g, axis=0), "o-", color=c, label=f"α = {a:g}")
        ax[1].fill_between(thetas, np.percentile(g, 25, axis=0), np.percentile(g, 75, axis=0), color=c, alpha=0.15)
    ax[1].axhline(1, color="k", lw=0.7)
    ax[1].set_xlabel("wave angle at the offshore depth h0 (deg)")
    ax[1].set_ylabel("gain (median, IQR over sites)")
    ax[1].legend(fontsize=8)
    ax[1].set_title("Gain by incidence angle")
    for a, c in zip(alphas, plt.cm.viridis(np.linspace(0, 0.9, len(alphas)))):
        d = np.array([r["dA_spread"] for r in out if r["alpha"] == a])
        d = d[np.isfinite(d)]
        ax[2].plot(np.sort(d), np.linspace(0, 1, len(d)), "o-", color=c, ms=3, label=f"α = {a:g}")
    ax[2].axvline(0, color="k", lw=0.7)
    ax[2].set_xlabel("change in absorbed fraction for 1 m of sea-level rise (site mean, ±45° spread)")
    ax[2].set_ylabel("cumulative fraction of sites")
    ax[2].legend(fontsize=8)
    ax[2].set_title("Sea-level rise, real seabed")
    fig.tight_layout()
    f = os.path.join(RD, f"gains_depth{'_' + tag if tag else ''}.png")
    fig.savefig(f, dpi=140)
    print("saved", f)


if __name__ == "__main__":
    main()
