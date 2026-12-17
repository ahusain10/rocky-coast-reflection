"""Prefractal coastline generators.

Coordinates: the coast runs from (0, 0) to (L, 0), with the sea at y > coast.
All curves are periodic in x with period L and leave/arrive horizontally,
so there is no corner at the periodic seam.
"""
import numpy as np


# ---------------------------------------------------------------- Koch type
def koch_ratio(theta):
    """Segment ratio r of the 4-segment generalised Koch generator."""
    return 1.0 / (2.0 + 2.0 * np.cos(theta))


def koch_dimension(theta):
    return np.log(4.0) / np.log(1.0 / koch_ratio(theta))


def koch_theta(D):
    """Generator angle giving similarity dimension D (1 <= D < 2)."""
    if D <= 1.0:
        return 0.0
    r = 4.0 ** (-1.0 / D)
    return float(np.arccos((1.0 / r - 2.0) / 2.0))


def koch_coast(D, n, L=1.0, into="land"):
    """Generalised Koch prefractal of dimension D after n generations.

    into='land': bumps point into the land (the sea fills fractal bays).
    into='sea' : bumps point into the sea (fractal headlands).
    Returns an (4**n + 1, 2) array of vertices from (0, 0) to (L, 0).
    Exact perimeter ratio: L_p / L = (4 r)**n, inner cutoff ell = L r**n.
    """
    theta = koch_theta(D)
    r = koch_ratio(theta)
    sgn = -1.0 if into == "land" else 1.0
    pts = np.array([[0.0, 0.0], [L, 0.0]])
    if D <= 1.0 or n == 0:
        return pts
    for _ in range(n):
        a, b = pts[:-1], pts[1:]
        d = b - a
        nrm = np.stack([-d[:, 1], d[:, 0]], axis=1)  # left normal, |nrm| = |d|
        p1 = a + r * d
        p2 = a + 0.5 * d + sgn * r * np.sin(theta) * nrm
        p3 = a + (1.0 - r) * d
        new = np.empty((4 * len(a) + 1, 2))
        new[0:-1:4] = a
        new[1::4] = p1
        new[2::4] = p2
        new[3::4] = p3
        new[-1] = b[-1]
        pts = new
    return pts


def koch_stats(D, n, L=1.0):
    theta = koch_theta(D)
    r = koch_ratio(theta)
    return dict(theta=theta, r=r, ell=L * r ** n, G=(4.0 * r) ** n if D > 1 else 1.0)


# ------------------------------------------------- random (fBm-like) coasts
def midpoint_coast(D, n, L=1.0, seed=0, amp=0.15):
    """Periodic random midpoint-displacement profile y(x), Hurst H = 2 - D.

    A graph-type coast (no overhangs); its box dimension is D between the
    inner cutoff L / 2**n and the outer cutoff L.
    """
    rng = np.random.default_rng(seed)
    H = 2.0 - D
    m = 2 ** n
    y = np.zeros(m + 1)
    step, sigma = m, amp * L
    while step > 1:
        half = step // 2
        mids = 0.5 * (y[0:-1:step] + y[step::step])
        y[half::step] = mids + sigma * rng.standard_normal(len(mids))
        sigma *= 0.5 ** H
        step = half
    y[-1] = y[0]
    x = np.linspace(0.0, L, m + 1)
    y = y - y.max()  # keep the coast at or below y = 0
    return np.stack([x, y], axis=1)


def perimeter(pts):
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def reentrant_vertices(pts):
    """Indices of interior vertices where the sea (left side) angle exceeds pi."""
    d_in = pts[1:-1] - pts[:-2]
    d_out = pts[2:] - pts[1:-1]
    cross = d_in[:, 0] * d_out[:, 1] - d_in[:, 1] * d_out[:, 0]
    return np.nonzero(cross < -1e-14)[0] + 1


if __name__ == "__main__":
    for D in (1.1, 1.2619, 4 / 3, 1.5):
        s = koch_stats(D, 5)
        p = koch_coast(D, 5)
        print(f"D={D:.4f} theta={np.degrees(s['theta']):6.2f} r={s['r']:.4f} "
              f"G={s['G']:.3f} perim={perimeter(p):.3f} ell={s['ell']:.2e} "
              f"depth={-p[:, 1].min():.3f} reentrant={len(reentrant_vertices(p))}")
