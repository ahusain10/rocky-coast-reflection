"""Field validation of the mild-slope model on the Monterey Peninsula (.venv).

Calibrate the rock admittance alpha on the stretch containing Hopkins Marine Station, where the reflected
energy fraction was measured as R^2 ~ 0.08 (O'Brien 2019), then predict, with no further tuning, the
reflection at the two ROXSI 2022 arrays (China Rock, Asilomar; 3-6%, Marques et al. 2025 / Collins et al.
2024). Each stretch is solved for the real coastline and a straight coast of the same rock and seabed
profile, at 7 angles and a fine alpha grid. Directional averages: normal incidence, cos-weighted +-45 deg
spread, and the buoy 46042 wave climate (exposed stretches only).
usage: ..\\.venv\\Scripts\\python.exe solve_validation.py  ->  ../results/real_solver_depth/validation.{csv,json}
"""
import os, sys, csv, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import solve_depth as sd
import ngsolve as ng
from analyze_depth import climate_weights

RV = os.path.join(HERE, "..", "results", "real_solver", "validation")
RD = os.path.join(HERE, "..", "results", "real_solver_depth")
ALPHAS = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
THETAS = sd.THETAS


def cases():
    T = {r["site"]: float(r["Tp_median"]) for r in csv.DictReader(open(os.path.join(HERE, "..", "results", "wave_climate.csv")))}["monterey_pg"]
    out = []
    meta, dmeta, arr, darr = sd.load_site("monterey_pg")
    d = next(x for x in dmeta["pieces"] if x["piece"] == 3 and x["level"] == "MHW")
    info = next(i for i in meta["pieces"] if i["piece"] == 3 and i["level"] == "MHW")
    q = arr["p3_MHW"][1:-1] - [info["pad"], 0.0]
    out.append(dict(name="hopkins", role="calibration", R2=0.08, q=q, L=info["chord"], T=T, lam10=meta["wavelength"],
                    depth=sd.Depth(darr["p3_MHW_z"], d, d["level_z"], 2.0, 10.0, info["chord"]),
                    bearing=d["normal_bearing"]))
    vm = json.load(open(os.path.join(RV, "sites.json")))
    va = np.load(os.path.join(RV, "sites.npz"))
    for name in ("china_rock", "asilomar"):
        m = vm[name]
        q = va[f"{name}_pts"][1:-1] - [m["pad"], 0.0]
        out.append(dict(name=name, role="validation", R2=m["R2_measured"], q=q, L=m["chord"], T=T, lam10=m["wavelength_10m"],
                        depth=sd.Depth(va[f"{name}_z"], m, m["level_z"], 2.0, 10.0, m["chord"]), bearing=m["normal_bearing"]))
    return out


def main():
    ng.SetNumThreads(4)
    rows = []
    f = os.path.join(RD, "validation.csv")
    if os.path.exists(f):
        rows = list(csv.DictReader(open(f)))
        for r in rows:
            for k in r:
                if k not in ("site", "geom", "role"):
                    r[k] = float(r[k])
    done = {(r["site"], r["geom"], r["theta"]) for r in rows}
    C = cases()
    for c in C:
        for geom in ("real", "straight"):
            for th in THETAS:
                if (c["name"], geom, th) in done:
                    continue
                res = sd.solve_cell(c["q"], c["L"], c["depth"], c["T"], c["lam10"], th, 2.0, straight=(geom == "straight"), alphas=ALPHAS)
                for r in res:
                    rows.append(dict(site=c["name"], role=c["role"], geom=geom, theta=th, alpha=r["alpha"], A_cell=r["A_cell"],
                                     A_flux=r["A_flux"], P=r["P"], chord=c["L"], h0=r["h0"]))
                print(f"{c['name']:11s} {geom:8s} th={th:+4.0f} A(0.3)={next(r['A_cell'] for r in res if r['alpha'] == 0.3):.4f} "
                      f"bal={max(abs(r['A_cell'] - r['A_flux']) for r in res):.1e}", flush=True)
                with open(f, "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
    # ---------------------------------------------------------------- analysis
    clim = json.load(open(os.path.join(RD, "wave_directions.json")))["monterey_pg"]
    res = {}
    for c in C:
        R = {}
        for a in ALPHAS:
            An, As = [], []
            for th in THETAS:
                rr = next(r for r in rows if r["site"] == c["name"] and r["geom"] == "real" and r["theta"] == th and r["alpha"] == a)
                st = next(r for r in rows if r["site"] == c["name"] and r["geom"] == "straight" and r["theta"] == th and r["alpha"] == a)
                P, L = rr["P"], rr["chord"]
                An.append((rr["A_cell"] * P - st["A_cell"] * (P - L)) / L)
                As.append(st["A_cell"])
            An, As = np.array(An), np.array(As)
            cw = np.cos(np.radians(THETAS))
            h0 = next(r["h0"] for r in rows if r["site"] == c["name"] and r["geom"] == "real" and r["theta"] == 0.0)
            th0, wcl, onshore = climate_weights(clim, c["bearing"], h0)
            Rc = Rcs = np.nan
            if onshore >= 0.2:
                tc = np.clip(th0, min(THETAS), max(THETAS))
                Rc = 1 - float((wcl * np.interp(tc, THETAS, An)).sum() / wcl.sum())
                Rcs = 1 - float((wcl * np.interp(tc, THETAS, As)).sum() / wcl.sum())
            R[a] = dict(normal=(1 - An[THETAS.index(0.0)], 1 - As[THETAS.index(0.0)]),
                        spread=(1 - (cw * An).sum() / cw.sum(), 1 - (cw * As).sum() / cw.sum()),
                        climate=(Rc, Rcs), onshore=onshore)
        res[c["name"]] = R
    out = {}
    print("\nReflected energy fraction, real coastline (straight coast) by alpha:")
    for c in C:
        print(f"  {c['name']:11s} " + "  ".join(f"a={a:.2f}: {res[c['name']][a]['spread'][0]:.3f} ({res[c['name']][a]['spread'][1]:.2f})" for a in ALPHAS))
    for scheme in ("normal", "spread", "climate"):
        Rh = np.array([res["hopkins"][a][scheme][0] for a in ALPHAS])
        if not np.all(np.isfinite(Rh)):
            Rh = np.array([res["hopkins"][a]["normal"][0] for a in ALPHAS])  # Hopkins faces into the bay
        # calibrate: R decreases with alpha; interpolate ln(alpha) against R
        o = np.argsort(Rh)
        acal = float(np.exp(np.interp(0.08, Rh[o], np.log(ALPHAS)[o])))
        lo = float(np.exp(np.interp(0.10, Rh[o], np.log(ALPHAS)[o])))
        hi = float(np.exp(np.interp(0.06, Rh[o], np.log(ALPHAS)[o])))
        line = f"\n[{scheme}] Hopkins calibration R2 = 0.08 -> alpha = {acal:.3f} (R2 0.06-0.10 -> alpha {lo:.3f}-{hi:.3f})"
        out[scheme] = dict(alpha=acal, alpha_range=[lo, hi])
        for name in ("china_rock", "asilomar"):
            Rv = np.array([res[name][a][scheme][0] for a in ALPHAS])
            Rs = np.array([res[name][a][scheme][1] for a in ALPHAS])
            pred = float(np.interp(np.log(acal), np.log(ALPHAS), Rv))
            rng = sorted(float(np.interp(np.log(x), np.log(ALPHAS), Rv)) for x in (lo, hi))
            pstr = float(np.interp(np.log(acal), np.log(ALPHAS), Rs))
            out[scheme][name] = dict(R_pred=pred, R_pred_range=rng, R_straight=pstr, measured="0.03-0.06")
            line += f"\n   {name:11s} predicted R2 = {pred:.3f} (range {rng[0]:.3f}-{rng[1]:.3f}); straight coast {pstr:.3f}; measured 0.03-0.06"
        print(line)
    json.dump(out, open(os.path.join(RD, "validation.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
