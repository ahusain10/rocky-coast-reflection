"""MSL and MHW (m above NAVD88) for every tide station in sites.py, from NOAA CO-OPS metadata.

usage: python -P -E tide_datums.py   -> ../results/tide_datums.json  {station: [MSL, MHW]}
"""
import os, sys, json, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sites import SITES, SPARE

OUT = os.path.join(HERE, "..", "results", "tide_datums.json")
URL = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations/{}/datums.json?units=metric"


def get(station):
    r = subprocess.run(["curl.exe", "-s", "-S", "-L", "--fail", URL.format(station)],
                       capture_output=True, text=True)
    d = json.loads(r.stdout)
    v = {x["name"]: x["value"] for x in d["datums"]}
    if "NAVD88" not in v:
        raise ValueError(f"{station}: no NAVD88 tie")
    return [round(v["MSL"] - v["NAVD88"], 3), round(v["MHW"] - v["NAVD88"], 3)], d.get("epoch")


out = {}
for s in SITES + SPARE:
    st = s.get("tide")
    if not st or st in out:
        continue
    try:
        out[st], epoch = get(st)
        print(f"{st}: MSL {out[st][0]:6.3f}  MHW {out[st][1]:6.3f} m NAVD88  (epoch {epoch}; first site {s['name']})")
    except Exception as e:
        print(f"{st}: FAILED {e}")
json.dump(out, open(OUT, "w"), indent=1)
print("saved", OUT)
