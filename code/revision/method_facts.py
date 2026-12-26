"""Facts quoted in the Methods of the revised manuscript (system Python). Reads saved files only.

usage: python -P -E method_facts.py  ->  prints, and writes results/revision/method_facts.json
"""
import os, sys, csv, json, glob, gzip
import numpy as np
from scipy import ndimage, stats

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)
from analyze_depth import ORDER
from sites import SITES

RES = os.path.join(ROOT, "results")
J = lambda *p: json.load(open(os.path.join(RES, *p)))
R = lambda *p: list(csv.DictReader(open(os.path.join(RES, *p))))
out = {}
wave = {r["site"]: r for r in R("wave_climate.csv")}
D, P = J("real_solver", "depth", "depth.json"), J("real_solver", "pieces", "pieces.json")

# seabed: boundary depth at the shoreline, slope and mild-slope measure after the solver's floor and smoothing
bd, steep, fill, h0s = [], [], {}, []
for s in ORDER:
    z = np.load(os.path.join(RES, "real_solver", "depth", f"{s}.npz"))
    pts = np.load(os.path.join(RES, "real_solver", "pieces", f"{s}.npz"))
    T, lam = float(wave[s]["Tp_median"]), float(wave[s]["wavelength_10m"])
    fill[s] = D[s]["cudem_filled_frac"]
    for d in D[s]["pieces"]:
        if d["level"] != "MHW":
            continue
        k, dx = d["piece"], d["dx"]
        raw = d["level_z"] - z[f"p{k}_MHW_z"].astype(float)
        h = np.maximum(ndimage.gaussian_filter(np.maximum(raw, 2.0), 10.0 / dx, mode="nearest"), 2.0)
        info = next(i for i in P[s]["pieces"] if i["piece"] == k and i["level"] == "MHW")
        q = pts[f"p{k}_MHW"][1:-1] - [info["pad"], 0.0]
        seg = np.hypot(*np.diff(q, axis=0).T)
        m = 0.5 * (q[1:] + q[:-1])
        hb = ndimage.map_coordinates(h, [(m[:, 1] - d["y0"]) / dx, (m[:, 0] - d["x0"]) / dx], order=1, mode="nearest")
        o = np.argsort(hb)
        cw = np.cumsum(seg[o]) / seg.sum()
        bd.append([np.average(hb, weights=seg)] + [hb[o][np.searchsorted(cw, p)] for p in (0.5, 0.95)])
        gy, gx = np.gradient(h, dx)
        X = d["x0"] + dx * np.arange(d["nx"])
        Y = d["y0"] + dx * np.arange(d["ny"])
        dom = (raw > 0) & (X[None, :] >= 0) & (X[None, :] <= d["chord"]) & (Y[:, None] <= q[:, 1].max() + lam)
        sl = np.hypot(gx, gy)[dom]
        steep.append([(sl > 1 / 3).mean(), np.median(sl), np.percentile(sl, 95)])
        i = int(np.clip(round((q[:, 1].max() + lam - d["y0"]) / dx), 0, d["ny"] - 1))
        h0s.append((s, k, float(np.median(h[i, (X >= 0) & (X <= d["chord"])]))))
bd, steep = np.array(bd), np.array(steep)
out["boundary_depth"] = dict(mean=np.median(bd[:, 0]), median=np.median(bd[:, 1]), p95=np.median(bd[:, 2]), max_mean=bd[:, 0].max())
out["slope"] = dict(frac_above_third_median=np.median(steep[:, 0]), frac_above_third_max=steep[:, 0].max(), median=np.median(steep[:, 1]), p95=np.median(steep[:, 2]))
out["h0"] = dict(min=min(h[2] for h in h0s), median=np.median([h[2] for h in h0s]), max=max(h[2] for h in h0s), below3=[h for h in h0s if h[2] < 3])
out["cudem_window_fill"] = {s: v for s, v in fill.items() if v}
out["outside_frac"] = [sum(d["outside_frac"] > 0 for s in ORDER for d in D[s]["pieces"]), max(d["outside_frac"] for s in ORDER for d in D[s]["pieces"]), sum(len(D[s]["pieces"]) for s in ORDER)]
# solver bookkeeping
rows = [r for s in ORDER for r in R("real_solver_depth", f"solve_{s}.csv")]
A = lambda k: np.array([float(r[k]) for r in rows])
g, bal = A("graze"), np.abs(A("A_cell") - A("A_flux"))
out["runs"] = dict(n=len(rows), graze_min=g.min(), graze_med=np.median(g), bal_med=np.median(bal), bal_big=sorted(bal[bal > 1e-3].tolist()), ndof=[np.median(A("ndof")), A("ndof").max()], lam0=[A("lam0").min(), A("lam0").max()],
                   chord=[A("chord").min(), np.median(A("chord")), A("chord").max()])
# directional records
W = J("real_solver_depth", "wave_directions.json")
B = {}
for s in ORDER:
    B[W[s]["buoy"]] = dict(years=W[s]["years"], n=W[s]["n"], with_dir=round(W[s]["frac_with_direction"], 3), sites=B.get(W[s]["buoy"], {}).get("sites", 0) + 1)
out["buoys"] = B
out["T"] = sorted({float(wave[s]["Tp_median"]) for s in ORDER})
sys.path.insert(0, HERE)
# the 8 m simplification runs: share of the excess absorption lost at normal incidence
M = {(r["site"], r["piece"], r["geom"], r["theta"], r["alpha"]): r for r in rows}
an = lambda r, st: (float(r["A_cell"]) * float(r["P"]) - float(st["A_cell"]) * (float(r["P"]) - float(r["chord"]))) / float(r["chord"])
for a in ("0.05", "0.1", "0.2", "0.5"):
    v = []
    for s in ORDER:
        ks = sorted({k[1] for k in M if k[0] == s})
        f = np.mean([an(M[(s, k, "MHW", "0.0", a)], M[(s, k, "STR_MHW", "0.0", a)]) for k in ks])
        m = np.mean([an(M[(s, k, "MHWsmooth", "0.0", a)], M[(s, k, "STR_MHW", "0.0", a)]) for k in ks])
        t = np.mean([float(M[(s, k, "STR_MHW", "0.0", a)]["A_cell"]) for k in ks])
        v.append((f - m) / (f - t))
    out[f"smooth8_{a}"] = float(np.median(v))
# rank correlations with wave power, one value per site
st = {r["site"]: r for r in R("coast_v2", "site_table.csv")}
out["site_table_columns"] = list(next(iter(st.values())).keys())
# mapped stretches against the US length-ratio inventory
us = {(r["site"], round(float(r["chord"]), 2), round(float(r["G"]), 5)) for r in R("length_ratio", "us.csv")} if "chord" in R("length_ratio", "us.csv")[0] else None
if us is not None:
    out["inventory_overlap"] = sum((s, round(i["chord"], 2), round(i["G_arc"], 5)) in us for s in ORDER for i in P[s]["pieces"] if i["level"] == "MHW")
json.dump(out, open(os.path.join(RES, "revision", "method_facts.json"), "w"), indent=1, default=float)
for k, v in out.items():
    print(k, v)
