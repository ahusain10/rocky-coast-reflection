"""Control experiments for the revised manuscript (.venv, NGSolve). Adds files only; earlier results are read, not changed.

factorial   Shoreline shape crossed with seabed treatment, at the same incident wave, offshore depth h0, period P,
            depth floor and alpha. The two diagonal cases exist already (mapped shoreline + 2-D seabed, straight
            shoreline + median profile). This adds, for all 77 stretches at mean high water:
              MAP_PROF  mapped shoreline over the common cross-shore profile h_ref(y)
              STR_2D    straight shoreline over the 2-D seabed; headland cells seaward of the line, land in the
                        lidar, carry the 2 m depth floor (they become 2 m shoals)
              STR_2DF   the same, but headland cells take the median sea depth of their row (alternative extension)
padding     One stretch per site, period widened by 1 and 2 offshore wavelengths of flat padding (mapped and straight).
validation  Hopkins, China Rock and Asilomar with the padding widened in the same way, all seven angles.
strcal      Straight coasts of the three field stretches at alpha above 0.5 (for a straight model calibrated by itself).
direct      The three field stretches at alpha up to 0.6, for the calibration of the flux through the stretch itself.
usage (with the .venv Python): control_runs.py MODE [--sites=a,b] [--theta=0] [--alphas=...] [--threads=4]
       ->  results/revision/<mode>_<site>.csv
"""
import os, sys, csv, time
import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)
import solve_depth as sd
import ngsolve as ng
from sites import SITES

OUT = os.path.join(ROOT, "results", "revision")
HMIN, SIGMA = 2.0, 10.0


class Swapped(sd.Depth):
    """Depth field that hands the solver the other seabed treatment: profile for mapped, 2-D for straight."""

    def cell(self, *a, straight=False):
        return super().cell(*a, straight=not straight)


class Filled(Swapped):
    """2-D seabed whose land cells take the median sea depth of their row (before smoothing)."""

    def __init__(self, z, m, level, hmin, sigma, chord):
        super().__init__(z, m, level, hmin, sigma, chord)
        self.h_plain = self.h
        raw = level - z.astype(float)
        h = np.maximum(raw, hmin)
        for i in range(h.shape[0]):
            sea = (raw[i] > 0) & self.cols
            h[i, raw[i] <= 0] = np.median(h[i, sea]) if sea.any() else hmin
        self.h = np.maximum(ndimage.gaussian_filter(h, sigma / self.dx, mode="nearest"), hmin)

    def row_median(self, y):  # same h0 as every other case of the stretch
        i = int(np.clip(round((y - self.ys[0]) / self.dx), 0, len(self.ys) - 1))
        return float(np.median(self.h_plain[i, self.cols]))


def period(depth, q, L, T, lam10, th, extra):
    """The solver's own period rule with the minimum padding widened by extra offshore wavelengths."""
    h0 = depth.row_median(float(q[:, 1].max()) + lam10)
    k0 = float(sd.ccg(T, h0)[1])
    lam0 = 2 * np.pi / k0
    return sd.choose_period(L, k0, np.sin(np.radians(th)), lam0, max(0.3 * lam0, 0.3 * lam10 + 5.0) + extra * lam0)[0]


def site_cases(site, first_only):
    meta, dmeta, arr, darr = sd.load_site(site)
    T = {r["site"]: float(r["Tp_median"]) for r in csv.DictReader(open(os.path.join(ROOT, "results", "wave_climate.csv")))}[site]
    for k in range(1 if first_only else meta["n_pieces"]):
        d = next(x for x in dmeta["pieces"] if x["piece"] == k and x["level"] == "MHW")
        info = next(i for i in meta["pieces"] if i["piece"] == k and i["level"] == "MHW")
        q = arr[f"p{k}_MHW"][1:-1] - [info["pad"], 0.0]
        yield dict(name=site, piece=k, q=q, L=info["chord"], T=T, lam10=meta["wavelength"],
                   dep=lambda cls, d=d, k=k: cls(darr[f"p{k}_MHW_z"], d, d["level_z"], HMIN, SIGMA, d["chord"]))


def field_cases():
    import solve_validation as sv
    for c in sv.cases():
        yield dict(name=c["name"], piece=0, q=c["q"], L=c["L"], T=c["T"], lam10=c["lam10"], dep=lambda cls, c=c: c["depth"])


def main():
    mode = sys.argv[1]
    opt = {a.split("=")[0][2:]: a.split("=", 1)[1] for a in sys.argv[2:] if a.startswith("--")}
    ng.SetNumThreads(int(opt.get("threads", 4)))
    os.makedirs(OUT, exist_ok=True)
    thetas = [float(t) for t in opt["theta"].split(",")] if "theta" in opt else None
    alphas = [float(a) for a in opt["alphas"].split(",")] if "alphas" in opt else None
    if mode in ("factorial", "padding"):
        names = opt["sites"].split(",") if "sites" in opt else [s["name"] for s in SITES]
        groups = [(s, lambda s=s: site_cases(s, mode == "padding")) for s in names]
    else:
        groups = [("field", field_cases)]
    for gname, cases in groups:
        f = os.path.join(OUT, f"{mode}_{gname}.csv")
        rows = list(csv.DictReader(open(f))) if os.path.exists(f) else []
        done = {(r["site"], int(r["piece"]), r["geom"], float(r["extra"]), float(r["theta"])) for r in rows}
        t0 = time.time()
        for c in cases():
            if mode == "factorial":
                plan = [(g, cls, st, 0.0, th) for th in (thetas or [0.0]) for g, cls, st in
                        (("MAP_PROF", Swapped, False), ("STR_2D", Swapped, True), ("STR_2DF", Filled, True))]
                al = alphas or [0.05, 0.1, 0.2, 0.3, 0.5]
            elif mode == "padding":
                plan = [(g, sd.Depth, st, ex, th) for ex in (1.0, 2.0) for g, st in (("MAP", False), ("STR", True)) for th in (thetas or [0.0, 30.0])]
                al = alphas or [0.05, 0.2, 0.3]
            elif mode == "validation":
                plan = [(g, sd.Depth, st, ex, th) for ex in (1.0, 2.0) for g, st in (("MAP", False), ("STR", True)) for th in (thetas or sd.THETAS)]
                al = alphas or [0.2, 0.25, 0.3, 0.35, 0.4]
            elif mode == "direct":
                plan = [("MAP", sd.Depth, False, ex, th) for ex in (0.0, 1.0, 2.0) for th in (thetas or sd.THETAS)]
                al = alphas or [0.2, 0.3, 0.4, 0.5, 0.6]
            else:
                plan = [("STR", sd.Depth, True, 0.0, th) for th in sd.THETAS]
                al = alphas or [0.5, 0.55, 0.6, 0.7]
            deps = {}
            for g, cls, st, ex, th in plan:
                if (c["name"], c["piece"], g, ex, th) in done:
                    continue
                if cls not in deps:
                    deps[cls] = c["dep"](cls)
                dep = deps[cls]
                P = period(dep, c["q"], c["L"], c["T"], c["lam10"], th, ex) if ex else None
                res = sd.solve_cell(c["q"], c["L"], dep, c["T"], c["lam10"], th, HMIN, straight=st, alphas=al, force_P=P)
                for r in res:
                    rows.append(dict(site=c["name"], piece=c["piece"], geom=g, extra=ex, theta=th, chord=c["L"], T=c["T"],
                                     **{k: r[k] for k in ("alpha", "A_cell", "A_piece", "F_flat", "A_flux", "P", "h0", "lam0", "ndof", "time")}))
                print(f"{c['name']:16s} p{c['piece']} {g:8s} ex={ex:.0f} th={th:+4.0f} P={res[0]['P']:6.0f} ndof={res[0]['ndof']:7d} "
                      f"bal={max(abs(r['A_cell'] - r['A_flux']) for r in res):.1e} t={res[0]['time'] * len(res):.0f}s", flush=True)
                with open(f, "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
        print(f"done {mode} {gname} {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
