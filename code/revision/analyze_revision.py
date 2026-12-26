"""Numbers for the revised manuscript (system Python). Reads the saved runs and the control runs, changes neither.

usage: python -P -E analyze_revision.py   ->  results/revision/summary.json, table_controls.csv, stretch_table.csv
Reflected fractions of a stretch, R = 1 - A, use three definitions of its absorption (all per unit incident flux):
  net     (P A_cell - (P - L) A_str) / L : change of the cell's absorption when the stretch replaces straight coast
  direct  flux through the stretch itself / flux incident on its chord
  cell    whole periodic cell, padding included (the quantity fixed exactly by the energy balance)
"""
import os, sys, csv, json, glob
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)
from analyze_depth import ORDER, load, climate_weights

RES = os.path.join(ROOT, "results")
RD, RS, RV = os.path.join(RES, "real_solver_depth"), os.path.join(RES, "real_solver"), os.path.join(RES, "revision")
THETAS = [-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0]
CW = np.cos(np.radians(THETAS))
F = lambda x: 4 * x / (1 + x) ** 2
med = lambda v: float(np.median(v))
q = lambda v, p=(25, 75): [float(x) for x in np.percentile(v, p)]


def rd(*p):
    f = os.path.join(RES, *p)
    return list(csv.DictReader(open(f))) if os.path.exists(f) else []


def cellrow(r):
    return dict(A=float(r["A_cell"]), P=float(r["P"]), L=float(r["chord"]), d=float(r["A_piece"]), bal=abs(float(r["A_cell"]) - float(r["A_flux"])))


def main():
    S = {}
    meta = json.load(open(os.path.join(RS, "pieces", "pieces.json")))
    G = {(s, int(i["piece"])): i["G_arc"] for s in ORDER for i in meta[s]["pieces"] if i["level"] == "MHW"}
    KEYS = sorted(G, key=lambda k: (ORDER.index(k[0]), k[1]))
    site = np.array([k[0] for k in KEYS])
    g = np.array([G[k] for k in KEYS])
    sm = lambda v: np.array([np.mean(v[site == s]) for s in ORDER])  # site means of a per-stretch array
    B = {}
    for r in load("") + load("a03"):
        B[(r["site"], int(r["piece"]), r["geom"], r["theta"], r["alpha"])] = cellrow(r)

    def three(k, th, a, m, st):
        """(net, direct, cell) absorption of case m against the reference straight case st."""
        return (m["A"] * m["P"] - st["A"] * (m["P"] - m["L"])) / m["L"], m["d"], m["A"]

    def base(k, th, a):
        return three(k, th, a, B[(*k, "MHW", th, a)], B[(*k, "STR_MHW", th, a)]), B[(*k, "STR_MHW", th, a)]["A"]

    AL = [0.05, 0.1, 0.2, 0.3, 0.5]
    # ------------------------------------------------ 1. baseline and the three definitions
    S["baseline"] = {}
    N0, S0, NS, SS = {}, {}, {}, {}
    for a in AL:
        x = np.array([[*base(k, 0.0, a)[0], base(k, 0.0, a)[1]] for k in KEYS])
        y = np.array([[np.average([base(k, t, a)[0][j] if j < 3 else base(k, t, a)[1] for t in THETAS], weights=CW) for j in range(4)] for k in KEYS])
        N0[a], S0[a], NS[a], SS[a] = x[:, 0], x[:, 3], y[:, 0], y[:, 3]
        out = {}
        for lab, z in (("normal", x), ("spread", y)):
            M = np.array([sm(z[:, j]) for j in range(4)])
            out[lab] = dict(R_straight=med(1 - M[3]), **{f"R_{n}": med(1 - M[j]) for j, n in enumerate(("net", "direct", "cell"))},
                            **{f"ratio_{n}": med((1 - M[j]) / (1 - M[3])) for j, n in enumerate(("net", "direct", "cell"))},
                            ratio_net_iqr=q((1 - M[0]) / (1 - M[3])), gain=med(M[0] / M[3]), gain_iqr=q(M[0] / M[3]),
                            sites_less=int((M[0] > M[3]).sum()), stretches_more=int((z[:, 0] < z[:, 3]).sum()))
        S["baseline"][f"{a:g}"] = out
    ex = [(k, lev, th, a) for k in KEYS for lev in ("MHW", "MHW+1") for th in THETAS for a in AL if (*k, lev, th, a) in B and
          three(k, th, a, B[(*k, lev, th, a)], B[(*k, "STR_" + lev, th, a)])[0] > 1]
    S["net_above_one"] = dict(n=len(ex), n_mhw=sum(e[1] == "MHW" for e in ex), max=max(three(e[0], e[2], e[3], B[(*e[0], e[1], e[2], e[3])], B[(*e[0], "STR_" + e[1], e[2], e[3])])[0] for e in ex),
                              n_pairs=sum((*k, lev, th, a) in B for k in KEYS for lev in ("MHW", "MHW+1") for th in THETAS for a in AL))
    # ------------------------------------------------ 2. shape x seabed control (normal incidence)
    C = {}
    for f in glob.glob(os.path.join(RV, "factorial_*.csv")):
        for r in csv.DictReader(open(f)):
            C[(r["site"], int(r["piece"]), r["geom"], float(r["theta"]), float(r["alpha"]))] = cellrow(r)
    have = [i for i, k in enumerate(KEYS) if all((*k, c, 0.0, a) in C for c in ("MAP_PROF", "STR_2D", "STR_2DF") for a in AL)]
    full = [s for s in ORDER if all(i in have for i in np.flatnonzero(site == s))]
    S["control"] = dict(n_stretches=len(have), n_sites=len(full))
    rows = []
    if full:
        sel = np.isin(site, full)
        smf = lambda v: np.array([np.mean(v[site == s]) for s in full])
        bal = [c["bal"] for c in C.values()]
        S["control"].update(n_solves=len(C), balance_max=max(bal))
        for a in AL:
            A = {"map_2d": N0[a], "str_prof": S0[a]}
            for c, n in (("MAP_PROF", "map_prof"), ("STR_2D", "str_2d"), ("STR_2DF", "str_2dfill")):
                A[n] = np.array([three(k, 0.0, a, C[(*k, c, 0.0, a)], B[(*k, "STR_MHW", 0.0, a)])[0] if (*k, c, 0.0, a) in C else np.nan for k in KEYS])
            Dd = {"map_2d": np.array([B[(*k, "MHW", 0.0, a)]["d"] for k in KEYS]), "str_prof": S0[a]}
            for c, n in (("MAP_PROF", "map_prof"), ("STR_2D", "str_2d"), ("STR_2DF", "str_2dfill")):
                Dd[n] = np.array([C[(*k, c, 0.0, a)]["d"] if (*k, c, 0.0, a) in C else np.nan for k in KEYS])
            R = {n: 1 - smf(v) for n, v in A.items()}
            Rd = {n: 1 - smf(v) for n, v in Dd.items()}
            d = dict(R={n: med(v) for n, v in R.items()}, R_direct={n: med(v) for n, v in Rd.items()})
            for n, (u, v) in dict(shape_on_profile=("map_prof", "str_prof"), shape_on_2d=("map_2d", "str_2d"), shape_on_2dfill=("map_2d", "str_2dfill"),
                                  seabed_on_straight=("str_2d", "str_prof"), seabedfill_on_straight=("str_2dfill", "str_prof"), seabed_on_mapped=("map_2d", "map_prof"), both=("map_2d", "str_prof")).items():
                d[n] = dict(ratio=med(R[u] / R[v]), iqr=q(R[u] / R[v]), max=float((R[u] / R[v]).max()), ratio_direct=med(Rd[u] / Rd[v]), diff=med(R[u] - R[v]),
                            sites_less=int((R[u] < R[v]).sum()), p=float(stats.wilcoxon(R[u] - R[v]).pvalue) if len(full) > 5 else None)
            inter = (R["map_2d"] - R["str_2d"]) - (R["map_prof"] - R["str_prof"])
            d["interaction"] = dict(median=med(inter), iqr=q(inter))
            S["control"][f"{a:g}"] = d
            for s, *v in zip(full, *R.values()):
                rows.append(dict(site=s, alpha=a, **{f"R_{n}": x for n, x in zip(R, v)}))
        with open(os.path.join(RV, "table_controls.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # ------------------------------------------------ 3. padding
    Pd = {}
    for f in glob.glob(os.path.join(RV, "padding_*.csv")):
        for r in csv.DictReader(open(f)):
            Pd[(r["site"], r["geom"], float(r["extra"]), float(r["theta"]), float(r["alpha"]))] = (cellrow(r), float(r["lam0"]))
    ps = [s for s in ORDER if all((s, c, e, t, a) in Pd for c in ("MAP", "STR") for e in (1.0, 2.0) for t in (0.0, 30.0) for a in (0.05, 0.2, 0.3))]
    S["padding"] = dict(n_sites=len(ps))
    if ps:
        for a in (0.05, 0.2, 0.3):
            for t in (0.0, 30.0):
                E = {0: np.array([base((s, 0), t, a)[0] for s in ps])}
                st = {0: np.array([base((s, 0), t, a)[1] for s in ps])}
                for e in (1.0, 2.0):
                    E[int(e)] = np.array([three(None, t, a, Pd[(s, "MAP", e, t, a)][0], Pd[(s, "STR", e, t, a)][0]) for s in ps])
                    st[int(e)] = np.array([Pd[(s, "STR", e, t, a)][0]["A"] for s in ps])
                d = {}
                for j, n in enumerate(("net", "direct", "cell")):
                    d[n] = dict(R=[med(1 - E[e][:, j]) for e in (0, 1, 2)], ratio=[med((1 - E[e][:, j]) / (1 - st[e])) for e in (0, 1, 2)],
                                gain=[med(E[e][:, j] / st[e]) for e in (0, 1, 2)],
                                abs_change_1=med(abs(E[1][:, j] - E[0][:, j])), abs_change_2=med(abs(E[2][:, j] - E[0][:, j])), max_change=float(np.max(abs(np.array([E[1][:, j], E[2][:, j]]) - E[0][:, j]))),
                                shift_2=med(E[2][:, j] - E[0][:, j]))
                S["padding"][f"a{a:g}_t{t:g}"] = d
        S["padding"]["P_over_L"] = [med([base_P / L for base_P, L in ((B[(s, 0, "MHW", 0.0, 0.2)]["P"], B[(s, 0, "MHW", 0.0, 0.2)]["L"]) for s in ps)])] + \
            [med([Pd[(s, "MAP", e, 0.0, 0.2)][0]["P"] / Pd[(s, "MAP", e, 0.0, 0.2)][0]["L"] for s in ps]) for e in (1.0, 2.0)]
        S["padding"]["max_net"] = {e: float(max(three(None, t, a, Pd[(s, "MAP", e, t, a)][0], Pd[(s, "STR", e, t, a)][0])[0] for s in ps for t in (0.0, 30.0) for a in (0.05, 0.2, 0.3))) for e in (1.0, 2.0)}
    # ------------------------------------------------ 4. field comparison
    V = {}
    for r in rd("real_solver_depth", "validation.csv"):
        V[(r["site"], {"real": "MAP", "straight": "STR"}[r["geom"]], 0.0, float(r["theta"]), float(r["alpha"]))] = (float(r["A_cell"]), float(r["P"]), float(r["chord"]), np.nan)
    for m in ("validation_field.csv", "strcal_field.csv", "direct_field.csv"):
        for r in rd("revision", m):
            V[(r["site"], r["geom"], float(r["extra"]), float(r["theta"]), float(r["alpha"]))] = (float(r["A_cell"]), float(r["P"]), float(r["chord"]), float(r["A_piece"]))

    def curve(s, extra, what):
        al = sorted({k[4] for k in V if k[0] == s and k[1] == ("STR" if what == "straight" else "MAP") and k[2] == extra})
        R = []
        for a in al:
            v = []
            for t in THETAS:
                st = V.get((s, "STR", extra, t, a), (np.nan,) * 4)
                if what == "straight":
                    v.append(st[0]); continue
                m = V.get((s, "MAP", extra, t, a), (np.nan,) * 4)
                v.append((m[0] * m[1] - st[0] * (m[1] - m[2])) / m[2] if what == "net" else (m[3] if what == "direct" else m[0]))
            R.append(1 - np.average(v, weights=CW))
        ok = np.isfinite(R)  # only admittances for which every solution exists
        return np.array(al)[ok], np.array(R)[ok]

    S["field"] = {}
    for extra in (0.0, 1.0, 2.0):
        for what in ("net", "direct", "cell", "straight"):
            try:
                a, Rh = curve("hopkins", extra, what)
                if min(len(curve(s, extra, what)[0]) for s in ("asilomar", "china_rock")) < 3:  # runs not finished
                    continue
            except KeyError:
                continue
            if len(a) < 3 or not np.all(np.isfinite(Rh)):
                continue
            o = np.argsort(Rh)
            inv = lambda R: float(np.exp(np.interp(R, Rh[o], np.log(a)[o])))
            cal, lo, hi = inv(0.08), inv(0.10), inv(0.06)
            if not (Rh.min() <= 0.06 and Rh.max() >= 0.10):  # no extrapolation beyond the solved admittances
                print("not bracketed:", what, extra); continue
            d = dict(alpha=cal, range=[lo, hi], bracketed=bool(Rh.min() <= 0.06 and Rh.max() >= 0.10), R_hopkins=dict(zip([f"{x:g}" for x in a], Rh.tolist())))
            for s in ("asilomar", "china_rock"):
                b, Rv = curve(s, extra, what)
                f = lambda x: float(np.interp(np.log(x), np.log(b), Rv))
                d[s] = [f(cal), *sorted((f(lo), f(hi)))]
            S["field"][f"{what}_extra{extra:g}"] = d
    # ------------------------------------------------ 5. length law on mapped coasts
    S["law"] = dict(G_range=[float(g.min()), med(g), float(g.max())])
    for a in AL:
        A, St = NS[a], SS[a]
        d, sc = F(a * g), St * F(a * g) / F(a)
        ga = sm(A) / sm(St)
        S["law"][f"{a:g}"] = dict(direct=med(A / d), direct_iqr=q(A / d), scaled=med(A / sc), scaled_iqr=q(A / sc), abs_direct=med(abs(A - d)), abs_scaled=med(abs(A - sc)),
                                  over5=int((abs(A - d) > 0.05).sum()), R_fem=med(1 - A), R_law=med(1 - d), R_fem_iqr=q(1 - A), R_straight=med(1 - St),
                                  rho_R=float(stats.spearmanr(1 - A, 1 - d)[0]), rho_site_gain=[float(x) for x in stats.spearmanr(sm(g), ga)],
                                  rho_site_ratio=[float(x) for x in stats.spearmanr(sm(g), (1 - sm(A)) / (1 - sm(St)))])
    A, d = NS[0.3], F(0.3 * g)
    w = int(np.argmin(A - d))
    S["law"]["worst"] = dict(stretch=list(KEYS[w]), R_fem=float(1 - A[w]), R_law=float(1 - d[w]), R_straight=float(1 - SS[0.3][w]), h0=float(next(r["h0"] for r in load("a03") if (r["site"], int(r["piece"])) == KEYS[w])))
    e_law, e_med = [], []
    for s in ORDER:
        tr, te = site != s, site == s
        off = np.median((d - A)[tr])
        e_law += list(abs((1 - A[te]) - (1 - d[te] + off)))
        e_med += list(abs((1 - A[te]) - np.median(1 - A[tr])))
    S["law"]["loso"] = dict(law_median=med(e_law), law_mean=float(np.mean(e_law)), const_median=med(e_med), const_mean=float(np.mean(e_med)))
    with open(os.path.join(RV, "stretch_table.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site", "piece", "G"] + [f"{n}_{a:g}" for a in AL for n in ("Rnet_spread", "Rstr_spread")])
        for i, k in enumerate(KEYS):
            w.writerow([*k, g[i]] + [x for a in AL for x in (1 - NS[a][i], 1 - SS[a][i])])
    # ------------------------------------------------ 6. directions on one common set of stretches
    pd_ = [r for r in rd("real_solver_depth", "pieces_depth.csv") if r["level"] == "MHW"]
    S["directions"] = {}
    for a in ("0.05", "0.1", "0.2", "0.5"):
        e = [r for r in pd_ if r["alpha"] == a and r["sheltered"] == "False" and r["A_net_clim"] not in ("", "nan")]
        ss = [s for s in ORDER if any(r["site"] == s for r in e)]
        S["directions"][a] = dict(n=len(e), sites=len(ss), **{m: med([np.mean([float(r[f"A_net_{m}"]) for r in e if r["site"] == s]) / np.mean([float(r[f"A_str_{m}"]) for r in e if r["site"] == s]) for s in ss]) for m in ("0", "spread", "clim")})
    # ------------------------------------------------ 7. water level
    al_, st_ = rd("coast_v2", "all_sites.csv"), {r["site"]: r for r in rd("coast_v2", "site_table.csv")}
    lev = lambda t: {r["site"]: float(r["G_4_16"]) for r in al_ if r["level_tag"] == t}
    g0, g1 = lev("MHW"), lev("MHW+1")
    dd, tr = np.array([g1[s] / g0[s] - 1 for s in ORDER]), np.array([float(st_[s]["dG_rel_per_m"]) for s in ORDER])
    S["level"] = dict(direct=dict(neg=int((dd < 0).sum()), median=med(dd), p=stats.binomtest(int((dd < 0).sum()), 20).pvalue), trend=dict(neg=int((tr < 0).sum()), median=med(tr), p=stats.binomtest(int((tr < 0).sum()), 20).pvalue))
    rng = np.random.default_rng(712)
    idx = rng.integers(0, 20, (50000, 20))
    summ = rd("real_solver_depth", "summary_depth.csv")
    CD = {}
    for f in glob.glob(os.path.join(RS, "solve_*.csv")):
        if "_test" in os.path.basename(f):
            continue
        for r in csv.DictReader(open(f)):
            i = next((i for i in meta[r["site"]]["pieces"] if i["piece"] == int(r["piece"]) and i["level"] == r["level"]), None)
            if i:
                a = float(r["alpha"])
                CD[(r["site"], int(r["piece"]), r["level"], a)] = (float(r["A_surf"]) * i["period"] - F(a) * (i["period"] - i["chord"])) / i["chord"]
    for a in ("0.05", "0.1", "0.2", "0.5"):
        T = {r["site"]: r for r in summ if r["alpha"] == a}
        x, y = np.array([float(T[s]["dA_spread"]) for s in ORDER]) * 100, np.array([float(T[s]["dA_0"]) for s in ORDER]) * 100
        c = np.array([100 * np.mean([CD[(s, p, "MHW+1", float(a))] - CD[(s, p, "MHW", float(a))] for (t, p, l, b) in CD if t == s and l == "MHW" and b == float(a) and (s, p, "MHW+1", float(a)) in CD]) for s in ORDER])
        S["level"][a] = dict(median=med(x), ci=q(np.median(x[idx], axis=1), (2.5, 97.5)), neg=int((x < 0).sum()), p=float(stats.wilcoxon(x).pvalue), min=float(x.min()), max=float(x.max()),
                             rho_direct=[float(v) for v in stats.spearmanr(dd, x)], rho_trend=[float(v) for v in stats.spearmanr(tr, x)], normal=med(y), const=med(c), const_neg=int((c < 0).sum()), const_p=float(stats.wilcoxon(c).pvalue),
                             diff=med(y - c), diff_p=float(stats.wilcoxon(y - c).pvalue), maine=med(x[15:]), pemaquid=float(x[ORDER.index("pemaquid")]))
    # ------------------------------------------------ 8. global scenario and its sensitivity
    reg = {}
    for f in ("us", "norway"):
        for r in rd("length_ratio", f"{f}.csv"):
            reg.setdefault(r["region"], {}).setdefault(r["site"], []).append(float(r["G"]))
    off = med(d - NS[0.3])  # law minus solver at alpha 0.3: solver R = law R + off

    def scenario(regions, alo, ahi, n=20000, seed=1, block=False):
        rng = np.random.default_rng(seed)
        a = np.exp(rng.uniform(np.log(alo), np.log(ahi), n))
        f, P = rng.uniform(0.40, 0.60, n), rng.normal(2.11, 0.05 / 1.96, n)
        blocks = [np.array(v) for r in regions for v in reg[r].values()]
        allG = np.concatenate(blocks)
        R = np.empty(n)
        for k in range(n):
            Gs = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]) if block else rng.choice(allG, len(allG))
            R[k] = np.clip(1 - F(a[k] * Gs) + off, 0, 1).mean()
        R0 = 1 - F(a)
        dP = f * P * (R0 - R)
        return dict(R_mapped=q(R, (5, 50, 95)), R_smooth=q(R0, (5, 50, 95)), dP=q(dP, (5, 50, 95)), share=q(dP / P * 100, (5, 50, 95)))

    val = json.load(open(os.path.join(RD, "validation.json")))["spread"]
    lo, hi = sorted(val["alpha_range"])
    allr = ["California", "Maine", "Norway"]
    S["global"] = dict(all=scenario(allr, lo, hi), site_blocks=scenario(allr, lo, hi, 5000, block=True),
                       **{f"only_{r}": scenario([r], lo, hi, 5000) for r in allr}, **{f"without_{r}": scenario([x for x in allr if x != r], lo, hi, 5000) for r in allr},
                       alpha_0p1_0p5=scenario(allr, 0.1, 0.5, 5000))
    if "cell_extra0" in S["field"]:
        S["global"]["cell_calibration"] = scenario(allr, *S["field"]["cell_extra0"]["range"], 5000)
    # ------------------------------------------------ 9. empirical estimator of Collins et al. 2024, eq. (21), at our Monterey waves
    wc = next(r for r in rd("wave_climate.csv") if r["site"] == "monterey_pg")
    H, T0 = float(wc[next(k for k in wc if k.lower().startswith("hs") and "med" in k.lower())]), float(wc["Tp_median"])
    L0 = 9.81 * T0 ** 2 / (2 * np.pi)
    est = lambda beta, zeta: 0.002 * np.sqrt(beta) / (H / L0) / np.sqrt(zeta)
    S["estimator"] = dict(H=H, T=T0, L0=L0, asilomar=[est(b, 2.52) for b in (0.09, 0.09, 0.10)], china_rock=[est(b, 2.52) for b in (0.09, 0.15, 0.18)])
    print("estimator (slopes at low, middle, high tide)", S["estimator"])
    json.dump(S, open(os.path.join(RV, "summary.json"), "w"), indent=1)
    return S


if __name__ == "__main__":
    S = main()
    short = lambda o: {k: short(v) for k, v in o.items() if k != "R_hopkins"} if isinstance(o, dict) else ([short(x) for x in o] if isinstance(o, list) else (round(o, 4) if isinstance(o, float) else o))
    for k, v in S.items():
        print("##", k)
        for kk, vv in (v.items() if isinstance(v, dict) else [("", v)]):
            print("  ", kk, short(vv))
