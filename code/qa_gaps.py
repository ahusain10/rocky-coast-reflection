"""QA: fraction of each site's MHW coastline that runs through (or within 2 m of) unmeasured pixels.

usage: python -P -E qa_gaps.py   -> ../results/coast_v2/qa_gaps.csv
A coastline drawn through data gaps is an artefact of gap filling; sites above the threshold are excluded.
"""
import os, sys, csv
import numpy as np
import rasterio
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sites import SITES, SPARE

RAW = os.path.join(HERE, "..", "data", "raw", "topobathy")
C2 = os.path.join(HERE, "..", "results", "coast_v2")
THRESH = 0.05

rows = []
for s in SITES + SPARE:
    name = s["name"]
    f, c = os.path.join(RAW, f"{name}.tif"), os.path.join(C2, f"{name}_contours.npz")
    if not (os.path.exists(f) and os.path.exists(c)):
        continue
    with rasterio.open(f) as src:
        gaps = np.isnan(src.read(1))
        inv = ~src.transform
    near = ndimage.binary_dilation(gaps, iterations=2)
    line = np.load(c)["MHW"]
    seg = np.hypot(*np.diff(line, axis=0).T)
    mid = 0.5 * (line[1:] + line[:-1])
    col, row = inv * (mid[:, 0], mid[:, 1])
    r = np.clip(np.floor(row).astype(int), 0, gaps.shape[0] - 1)
    k = np.clip(np.floor(col).astype(int), 0, gaps.shape[1] - 1)
    frac = float(np.sum(seg[near[r, k]]) / np.sum(seg))
    rows.append(dict(site=name, gap_fraction=frac, window_gap_fraction=float(gaps.mean()),
                     status="OK" if frac <= THRESH else "EXCLUDE"))
    print(f"{name:16s} coastline in/near gaps: {100 * frac:5.1f}%   (window gaps {100 * gaps.mean():4.0f}%)  "
          f"{'OK' if frac <= THRESH else 'EXCLUDE'}")
with open(os.path.join(C2, "qa_gaps.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
