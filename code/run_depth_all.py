"""Run solve_depth.py for many sites in parallel worker processes (.venv).

usage: ..\\.venv\\Scripts\\python.exe run_depth_all.py [--workers=4] [--threads=2] [--sites=a,b] [extra solve_depth options]
Logs: ../results/real_solver_depth/logs/<site>[_<tag>].log
"""
import os, sys, subprocess, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sites import SITES

PY = sys.executable
LOGS = os.path.join(HERE, "..", "results", "real_solver_depth", "logs")


def run(site, extra, tag):
    os.makedirs(LOGS, exist_ok=True)
    log = os.path.join(LOGS, f"{site}{'_' + tag if tag else ''}.log")
    t0 = time.time()
    with open(log, "w") as fh:
        r = subprocess.run([PY, os.path.join(HERE, "solve_depth.py"), site] + extra, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
    return site, r.returncode, time.time() - t0


def main():
    opt = {a.split("=")[0][2:]: a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--") and "=" in a}
    workers = int(opt.pop("workers", 4))
    sites = opt.pop("sites").split(",") if "sites" in opt else [s["name"] for s in SITES]
    opt.setdefault("threads", "2")
    tag = opt.get("tag", "")
    extra = [f"--{k}={v}" for k, v in opt.items()]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for site, rc, dt in ex.map(lambda s: run(s, extra, tag), sites):
            print(f"{site:16s} exit {rc}  {dt / 60:5.1f} min   (elapsed {(time.time() - t0) / 60:5.1f} min)", flush=True)


if __name__ == "__main__":
    main()
