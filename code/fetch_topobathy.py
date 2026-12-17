"""Fetch a 1 m topobathy window for each site and save it in metres (UTM, NAVD88).

usage: python -P -E fetch_topobathy.py [site ...]     (default: all sites in sites.py)
Writes ../data/raw/topobathy/<site>.tif. Geographic (EPSG:6318) sources are reprojected to UTM at 1 m.
"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds, reproject, Resampling
from rasterio.transform import from_origin

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sites import SITES, SPARE, DATASETS, UTM_EPSG

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.vrt")
os.environ.setdefault("GDAL_HTTP_MULTIRANGE", "YES")
os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "3")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "raw", "topobathy")


def utm_window(site):
    epsg = UTM_EPSG[site["ds"]]
    if "utm" in site:
        x0, x1, y0, y1 = site["utm"]
    else:
        lon0, lon1, lat0, lat1 = site["lonlat"]
        x0, y0, x1, y1 = transform_bounds("EPSG:4326", f"EPSG:{epsg}", lon0, lat0, lon1, lat1)
    return epsg, (np.floor(x0), np.ceil(x1), np.floor(y0), np.ceil(y1))


def fetch(site):
    name = site["name"]
    out = os.path.join(OUT, f"{name}.tif")
    if os.path.exists(out):
        return name, "exists", 0.0
    t0 = time.time()
    epsg, (x0, x1, y0, y1) = utm_window(site)
    with rasterio.Env():
        with rasterio.open("/vsicurl/" + DATASETS[site["ds"]]) as src:
            nx, ny = int(x1 - x0), int(y1 - y0)
            dst_tr = from_origin(x0, y1, 1.0, 1.0)
            dst = np.full((ny, nx), np.nan, dtype="float32")
            # projected sources are already in the site's UTM zone (NAD83 realisations differ by cm)
            if src.crs.is_geographic:
                # read the source window covering the UTM box (with margin), then reproject to 1 m UTM
                b = transform_bounds(f"EPSG:{epsg}", src.crs, x0 - 20, y0 - 20, x1 + 20, y1 + 20)
                win = from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
                z = src.read(1, window=win, masked=True).astype("float32").filled(np.nan)
                reproject(z, dst, src_transform=src.window_transform(win), src_crs=src.crs,
                          src_nodata=np.nan, dst_transform=dst_tr, dst_crs=f"EPSG:{epsg}",
                          dst_nodata=np.nan, resampling=Resampling.bilinear)
            else:
                win = from_bounds(x0, y0, x1, y1, transform=src.transform).round_offsets().round_lengths()
                z = src.read(1, window=win, masked=True, boundless=True).astype("float32").filled(np.nan)
                dst[: z.shape[0], : z.shape[1]] = z[:ny, :nx]
    os.makedirs(OUT, exist_ok=True)
    prof = dict(driver="GTiff", height=ny, width=nx, count=1, dtype="float32", crs=f"EPSG:{epsg}",
                transform=dst_tr, nodata=np.nan, compress="deflate", tiled=True, predictor=3)
    with rasterio.open(out, "w", **prof) as f:
        f.write(dst, 1)
    return name, f"{ny}x{nx} z {np.nanmin(dst):.1f}..{np.nanmax(dst):.1f} nan {np.mean(np.isnan(dst)):.2f}", time.time() - t0


def _safe(s):
    try:
        return fetch(s)
    except Exception as e:  # keep going; report the failure
        return s["name"], f"FAILED: {type(e).__name__}: {e}", 0.0


if __name__ == "__main__":
    want = sys.argv[1:]
    todo = [s for s in SITES + SPARE if (not want and s in SITES) or s["name"] in want]
    with ThreadPoolExecutor(max_workers=3) as ex:
        for name, msg, dt in ex.map(_safe, todo):
            print(f"{name:16s} {msg} ({dt:.0f}s)", flush=True)
