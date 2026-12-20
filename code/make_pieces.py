"""Cut each site's real coastline into solver-ready periodic pieces (runs in system Python: rasterio).

For every site: the MHW and MHW+1 contours from coast_v2.py are oriented with the sea on the left,
cut into pieces of chord ~CHORD m (same stretch of coast at both levels), rotated so the chord lies
on the x-axis, simplified (Douglas-Peucker, TOL m), checked to stay strictly inside the periodic
strip, and padded with flat coast so the period P = (n + 1/2) * lambda (no grazing Floquet order).
Also stores a smoothed copy of the MHW piece (features below SMOOTH m removed) as a baseline.
usage: python -P -E make_pieces.py   -> ../results/real_solver/pieces/<site>.npz + pieces.json
"""
import os, sys, csv, json
import numpy as np
import rasterio
from shapely.geometry import LineString

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sites import SITES

RAW = os.path.join(HERE, "..", "data", "raw", "topobathy")
C2 = os.path.join(HERE, "..", "results", "coast_v2")
OUT = os.path.join(HERE, "..", "results", "real_solver", "pieces")
CHORD, TOL, SMOOTH, MAXP = 800.0, 0.5, 8.0, 4


def orient(line, z, inv, level):
    """Return the line oriented so that the sea (z < level) lies on its left."""
    rng = np.random.default_rng(0)
    idx = rng.choice(len(line) - 1, size=min(200, len(line) - 1), replace=False)
    votes = 0
    for i in idx:
        a, b = line[i], line[i + 1]
        d = b - a
        n = np.hypot(*d)
        if n < 1e-6:
            continue
        left = 0.5 * (a + b) + 3.0 * np.array([-d[1], d[0]]) / n
        c, r = inv * (left[0], left[1])
        r, c = int(np.floor(r)), int(np.floor(c))
        if 0 <= r < z.shape[0] and 0 <= c < z.shape[1] and np.isfinite(z[r, c]):
            votes += 1 if z[r, c] < level else -1
    return line if votes >= 0 else line[::-1]


def to_frame(piece):
    """Rotate/translate so piece[0] -> (0,0) and piece[-1] -> (chord, 0)."""
    a, b = piece[0], piece[-1]
    d = b - a
    L = np.hypot(*d)
    c, s = d / L
    R = np.array([[c, s], [-s, c]])
    return (piece - a) @ R.T, L


def valid(p, L):
    x = p[1:-1, 0]
    return len(p) > 10 and np.all(x > 0.5) and np.all(x < L - 0.5)


def settle_ends(line, i, j, min_chord):
    """Move the piece ends to the outermost coast points near each end (in the piece frame) until the
    whole piece lies strictly between its end-points along the chord. Returns (i, j) or None."""
    for _ in range(12):
        p, L = to_frame(line[i:j + 1])
        if L < min_chord:
            return None
        x = p[:, 0]
        n = len(x)
        k0 = int(np.argmin(x[: max(2, n // 3)]))
        k1 = n - 1 - int(np.argmin(-x[::-1][: max(2, n // 3)]))
        if k0 == 0 and k1 == n - 1:
            return (i, j) if valid(p, L) else None
        i, j = i + k0, i + k1
    return None


def simplify(p, tol):
    q = np.asarray(LineString(p).simplify(tol, preserve_topology=True).coords)
    q[0], q[-1] = p[0], p[-1]
    return q


def pad(p, L, lam):
    n = int(np.ceil((L + 0.6 * lam) / lam - 0.5))
    P = (n + 0.5) * lam
    e = 0.5 * (P - L)
    pts = np.vstack([[0.0, 0.0], p + [e, 0.0], [P, 0.0]])
    return pts, P, e


def cumlen(line):
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]


def site_pieces(s, datums):
    """Find the piece end-indices for one site. Returns (mhw, z, transform, c0, c1, found), where
    found holds (i, j, i1, j1): the MHW piece c0[i:j+1] and the matching MHW+1 piece c1[i1:j1+1]."""
    name = s["name"]
    msl, mhw = tuple(s["datum"]) if "datum" in s else tuple(datums[s["tide"]])
    cont = np.load(os.path.join(C2, f"{name}_contours.npz"))
    with rasterio.open(os.path.join(RAW, f"{name}.tif")) as src:
        z = src.read(1)
        tr = src.transform
    inv = ~tr
    c0 = orient(cont["MHW"], z, inv, mhw)
    c1 = orient(cont["MHW+1"], z, inv, mhw + 1.0)
    s0 = cumlen(c0)
    found, start = [], 0.0
    while start < s0[-1] - CHORD:
        i = int(np.searchsorted(s0, start))
        d = np.hypot(*(c0[i:] - c0[i]).T)
        far = np.nonzero(d >= CHORD)[0]
        if len(far) == 0:
            break
        j = i + int(far[0])
        ok = False
        ij = settle_ends(c0, i, j, 0.6 * CHORD)
        if ij:
            i, j = ij
            # same stretch at MHW+1: nearest vertices to the MHW piece ends, then settle them too
            i1 = int(np.argmin(np.hypot(*(c1 - c0[i]).T)))
            j1 = int(np.argmin(np.hypot(*(c1 - c0[j]).T)))
            if j1 > i1 + 10:
                ij1 = settle_ends(c1, i1, j1, 0.6 * CHORD)
                if ij1:
                    i1, j1 = ij1
                    ok = True
        if ok:
            found.append((i, j, i1, j1))
            start = s0[j]
        else:
            start += 50.0
    # keep at most MAXP pieces, evenly spread along the coast
    if len(found) > MAXP:
        found = [found[k] for k in np.linspace(0, len(found) - 1, MAXP).round().astype(int)]
    return mhw, z, tr, c0, c1, found


def main():
    # optional: --tol=<m> (simplification ruler) and --out=<folder under results/real_solver> for resolution tests
    global TOL, OUT
    for a in sys.argv[1:]:
        if a.startswith("--tol="):
            TOL = float(a.split("=")[1])
        if a.startswith("--out="):
            OUT = os.path.join(HERE, "..", "results", "real_solver", a.split("=")[1])
    wave = {r["site"]: float(r["wavelength_10m"]) for r in csv.DictReader(open(os.path.join(HERE, "..", "results", "wave_climate.csv")))}
    datums = json.load(open(os.path.join(HERE, "..", "results", "tide_datums.json")))
    os.makedirs(OUT, exist_ok=True)
    meta = {}
    for s in SITES:
        name = s["name"]
        lam = wave[name]
        mhw, z, tr, c0, c1, found = site_pieces(s, datums)
        arrays, info = {}, []
        for k, (i, j, i1, j1) in enumerate(found):
            for tag, line, a, b in (("MHW", c0, i, j), ("MHW+1", c1, i1, j1)):
                p, L = to_frame(line[a:b + 1])
                q = simplify(p, TOL)
                pts, P, e = pad(q, L, lam)
                arrays[f"p{k}_{tag}"] = pts
                # G_arc: length of the simplified line (the solver's geometry) / chord; G_raw: the raw contour
                info.append(dict(piece=k, level=tag, chord=L, period=P, pad=e, n_vertices=len(q),
                                 arc_len=float(cumlen(q)[-1]), G_arc=float(cumlen(q)[-1] / L), G_raw=float(cumlen(p)[-1] / L)))
            # smoothed baseline of the MHW piece (features below ~SMOOTH m removed)
            p, L = to_frame(c0[i:j + 1])
            qs = simplify(p, SMOOTH)
            pts, P, e = pad(qs, L, lam)
            arrays[f"p{k}_MHWsmooth"] = pts
            info.append(dict(piece=k, level="MHWsmooth", chord=L, period=P, pad=e, n_vertices=len(qs),
                             arc_len=float(cumlen(qs)[-1]), G_arc=float(cumlen(qs)[-1] / L)))
        np.savez_compressed(os.path.join(OUT, f"{name}.npz"), **arrays)
        meta[name] = dict(wavelength=lam, n_pieces=len(found), pieces=info)
        print(f"{name:16s} lambda={lam:5.0f} m  pieces={len(found)}  "
              + "  ".join(f"[{d['level']}: chord {d['chord']:.0f} m, {d['n_vertices']} v, arc/chord {d['G_arc']:.2f}]"
                          for d in info[:3]), flush=True)
    json.dump(meta, open(os.path.join(OUT, "pieces.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
