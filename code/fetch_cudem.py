"""Fetch NOAA NCEI CUDEM 1/9 arc-second topobathy (NAVD88) on each site's topobathy grid.

CUDEM merges lidar, multibeam and NOS soundings, so it covers the seabed where the lidar topobathy
has gaps (turbid water, e.g. Maine). Used only to fill those gaps (make_depth.py).
usage: python -P -E fetch_cudem.py [site ...]   (default: the Maine sites)
Writes ../data/raw/cudem/<site>.tif on the same grid as ../data/raw/topobathy/<site>.tif.
"""
import os, sys, time
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds, reproject, Resampling

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sites import SITES

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.vrt")
os.environ.setdefault("GDAL_HTTP_MULTIRANGE", "YES")
os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "3")

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "/vsicurl/https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/NCEI_ninth_Topobathy_2014_8483/"
VRTS = [BASE + "NCEI_ninth_Topobathy_2014_m8483_EPSG-4269.vrt", BASE + "NCEI_ninth_Topobathy_2014_m8483_EPSG-4269_1.vrt"]
TB = os.path.join(HERE, "..", "data", "raw", "topobathy")
OUT = os.path.join(HERE, "..", "data", "raw", "cudem")


def fetch(name):
    t0 = time.time()
    with rasterio.open(os.path.join(TB, f"{name}.tif")) as ref:
        crs, tr, shape, bnds = ref.crs, ref.transform, ref.shape, ref.bounds
    dst = np.full(shape, np.nan, dtype="float32")
    for v in VRTS:
        with rasterio.open(v) as src:
            b = transform_bounds(crs, src.crs, *bnds, densify_pts=21)
            sb = src.bounds
            if b[2] < sb.left or b[0] > sb.right or b[3] < sb.bottom or b[1] > sb.top:
                continue
            pad = 10 * abs(src.transform.a)
            win = from_bounds(b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad, transform=src.transform)
            win = win.round_offsets().round_lengths()
            z = src.read(1, window=win, masked=True, boundless=True).astype("float32").filled(np.nan)
            if not np.isfinite(z).any():
                continue
            part = np.full(shape, np.nan, dtype="float32")
            reproject(z, part, src_transform=src.window_transform(win), src_crs=src.crs, src_nodata=np.nan,
                      dst_transform=tr, dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.bilinear)
            dst = np.where(np.isfinite(dst), dst, part)
    os.makedirs(OUT, exist_ok=True)
    prof = dict(driver="GTiff", height=shape[0], width=shape[1], count=1, dtype="float32", crs=crs,
                transform=tr, nodata=np.nan, compress="deflate", tiled=True, predictor=3)
    with rasterio.open(os.path.join(OUT, f"{name}.tif"), "w", **prof) as f:
        f.write(dst, 1)
    fin = np.isfinite(dst)
    return f"{name:16s} cover {fin.mean():.2f} z {np.nanmin(dst) if fin.any() else np.nan:.1f}..{np.nanmax(dst) if fin.any() else np.nan:.1f} ({time.time() - t0:.0f}s)"


if __name__ == "__main__":
    want = sys.argv[1:] or [s["name"] for s in SITES if s["ds"] == "maine"]
    for n in want:
        try:
            print(fetch(n), flush=True)
        except Exception as e:
            print(f"{n:16s} FAILED: {type(e).__name__}: {e}", flush=True)
