# Coastline shape strongly reduces wave reflection from rocky shores

Code and processed data for the paper

> Akhlaq Husain and Aneeq Husain, *Coastline shape strongly reduces wave reflection from rocky shores* (submitted).

Correspondence: Akhlaq Husain, Department of Mathematics, Jamia Millia Islamia, New Delhi, India (ahusain10@jmi.ac.in).

The paper solves the wave equations with exponentially accurate *hp* finite elements and shows that, at the same local losses, the irregular outline of a rocky shore lowers the wave energy that it reflects. This repository contains everything needed to reproduce its numbers and figures:

- the theory checks on prefractal coasts;
- the extraction of 20 rocky coastlines from 1 m topobathymetric lidar (California and Maine);
- mild-slope solutions over the measured seabed for 77 coastline stretches and seven wave angles;
- the control runs that exchange the seabeds of the mapped and the straight shorelines, and that widen the straight padding;
- the comparison with reflection reported on the Monterey Peninsula;
- the length ratios of Norwegian coasts;
- a conditional global scenario.

## Layout

```
code/        all scripts (run from inside code/; paths are relative to it)
results/     processed data and solver outputs used in the paper (CSV, JSON, NPZ)
data/        raw downloads go here (not included; the fetch scripts download them)
code/revision/, results/revision/   control runs, analysis, figures and tables of the current version of the paper
manuscript/  output of the earlier figure scripts
manuscript_revised/  output of code/revision (created when the scripts run)
```

## Environments

Two Python environments are used, because NGSolve and the GIS stack are installed separately:

| Environment | Used for | Install |
|---|---|---|
| FEM | all finite-element runs (`solve_*.py`, `run_*.py`, `revision/control_runs.py`, `fig1_paper.py`, `fig_real_field.py`, `extended_data.py`) | `pip install -r requirements-fem.txt` |
| GIS | data download and coastline processing (`fetch_*.py`, `coast_v2.py`, `make_*.py`, `length_ratio.py`, `analyze_*.py`, `global_estimate.py`, figures 3–5, and `code/revision/` except `control_runs.py`) | `pip install -r requirements-gis.txt` |

The runs in the paper used Python 3.12 and NGSolve 6.2.2608 on Windows. `run_depth_all.py` runs sites in parallel; each worker needs about 2.5 GB of RAM.

## Reproducing the paper

All commands are run from `code/`. The solver outputs are in `results/`, so the numbers, tables and figures of the paper can be rebuilt with step 6 alone.

Steps 1–5 describe the base runs. The figure numbers in them refer to an earlier version of the paper, and step 6 gives the current ones.

1. **Theory on prefractal coasts (Fig. 1, Extended Data Fig. 2).**
   - `run_sweep.py sub`, `run_sweep.py rand` and `run_sweep.py super` write `results/sweep_*.csv`.
   - `run_convergence.py` runs the p-convergence check.
   - `analyze_sub.py` and `analyze_super.py` summarise the sweeps.
   - `fig1_paper.py` draws Fig. 1.
2. **Coastlines from lidar.**
   - `sites.py` lists the 20 sites, their datasets, tide stations and wave buoys.
   - `fetch_topobathy.py` downloads the NOAA topobathy (1 m, NAVD88).
   - `fetch_cudem.py` fills the Maine seabed gaps from NOAA CUDEM.
   - `tide_datums.py` gets the tidal datums; `wave_climate.py` and `wave_directions.py` get the NDBC wave climate.
   - `coast_v2.py` traces the coastlines; `qa_gaps.py` checks them for data gaps; `analyze_sites.py` measures dimensions and roughness change with sea level.
3. **Coastline stretches and seabed.**
   - `make_pieces.py` cuts the stretches (about 800 m chords).
   - `make_depth.py` samples the seabed around each stretch.
   - `validation_sites.py` cuts the stretches centred on the measurement sites.
4. **Mild-slope solutions over the measured seabed.**
   - `solve_depth.py --verify` runs the exact and 1-D checks.
   - `run_depth_all.py --workers=2` runs all 20 sites (8,932 solves; about 1.5 h on 8 cores).
   - The sensitivity runs use `run_depth_all.py` with `--tag=hmin1 --hmin=1 --pieces=0 --geoms=MHW,STR_MHW --theta=0,30`, and likewise `hmin3`, `sig5`, `sig20`, `gap2` and `p5`.
   - The calibrated rock uses `run_depth_all.py --tag=a03 --alphas=0.3 --geoms=MHW,STR_MHW`.
   - `solve_validation.py` calibrates at Hopkins Marine Station and predicts the ROXSI sites.
   - The shoreline-resolution check re-cuts the stretches with `make_pieces.py --tol=0.25 --out=pieces_tol025` (likewise 1 and 2 m), solves them with `run_depth_all.py --tag=tol025 --piecesdir=pieces_tol025 --pieces=0 --geoms=MHW,STR_MHW --theta=0,30 --alphas=0.05,0.2,0.3,0.5`, and compares with `resolution_check.py`.
   - `solve_real.py` is the earlier constant-depth (Helmholtz) solver, kept for the comparison in the paper.
5. **Analysis and figures.**
   - `analyze_depth.py` and `sensitivity_depth.py` produce the main results.
   - `length_ratio.py` computes the US and Norwegian length ratios; the Norwegian lidar comes from the Kartverket WCS.
   - `global_estimate.py` runs the global Monte Carlo.
   - `fig_real_field.py monterey_pg 3 0 0.3` draws the wave field for Fig. 2.
   - `fig_paper.py monterey_pg 3` draws Figs. 2–4, `fig5_validation_global.py` draws Fig. 5, and `extended_data.py` makes the Extended Data figures and tables.

6. **Control runs, figures and tables of the paper** (`revision/`).
   - `revision/control_runs.py MODE` (FEM environment) adds the control solutions. The modes are `factorial` (shoreline crossed with seabed, 77 stretches), `padding` (wider straight padding, one stretch per site), and `validation`, `strcal` and `direct` (the three Monterey stretches). Their outputs are in `results/revision/`.
   - `revision/analyze_revision.py` computes the numbers quoted in the paper and writes `summary.json`, `table_controls.csv` and `stretch_table.csv`.
   - `revision/tables_revision.py` writes Extended Data Tables 1–5.
   - `revision/figures_revision.py` draws the figures. Without arguments it draws all of them.
   - `revision/method_facts.py` prints the facts quoted in the Methods. It needs the NDBC records in `data/raw/`.

| Figure in the paper | Argument of `figures_revision.py` |
|---|---|
| Fig. 1, mapped shorelines and wave field | `fig1` (needs the Monterey terrain model from `fetch_topobathy.py`) |
| Fig. 2, reflection of mapped and straight shorelines | `fig2` |
| Fig. 3, length law | `fig3` |
| Fig. 4, comparison with reported reflection | `fig4` |
| Fig. 5, water level | `fig5` |
| Extended Data Fig. 1, three definitions of the reflected fraction | `ed1` |
| Extended Data Fig. 2, Koch coasts and convergence | `ed2` |
| Extended Data Fig. 3, Koch coasts at larger kL | `ed3` |
| Extended Data Fig. 4, length ratios and global scenario | `ed4` |
| Extended Data Fig. 5, verification | `ed5` |

## Main outputs in `results/`

| File | Contents |
|---|---|
| `sweep_sub.csv`, `sweep_rand.csv`, `sweep_super.csv`, `convergence_koch.csv` | prefractal-coast runs |
| `coast_v2/*_contours.npz`, `coast_v2/site_table.csv` | coastlines at MSL, MHW and MHW + 0.5, 1 and 2 m; site geometry |
| `real_solver/pieces/`, `real_solver/depth/`, `real_solver/validation/` | coastline stretches and the seabed grids around them |
| `real_solver_depth/solve_<site>.csv` | every mild-slope solve: site, stretch, geometry, angle, α, absorbed fraction, energy-balance check |
| `real_solver_depth/summary_depth.csv`, `pieces_depth.csv` | gains, reflection, sea-level change by site and stretch |
| `real_solver_depth/sensitivity.csv`, `verification.csv`, `validation.{csv,json}` | sensitivity, verification and field validation |
| `revision/factorial_<site>.csv`, `revision/padding_<site>.csv` | seabed and padding control runs |
| `revision/validation_field.csv`, `strcal_field.csv`, `direct_field.csv` | control runs for the Monterey comparison |
| `revision/stretch_table.csv` | length ratio of the simplified shoreline and reflected fractions of every stretch |
| `revision/summary.json` | the numbers quoted in the paper |
| `length_ratio/us.csv`, `length_ratio/norway.csv` | length-to-chord ratio of every stretch |
| `global/global_estimate.json` | global estimate (5–50–95%) |

**Length ratio.** The column `G_arc` in the solver outputs is the length ratio before the shoreline is simplified. The paper uses the ratio of the shoreline simplified at 0.5 m, which is the column `G` of `revision/stretch_table.csv`.

## Data sources (all public)

| Data | Source |
|---|---|
| NOAA coastal topobathymetric lidar DEMs (CoNED California 8657, 8658 and 9181; NGS Coastal Maine 10422) | https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com |
| NOAA NCEI CUDEM 1/9-arc-second topobathymetry | doi:10.25921/ds9v-ky35 |
| Tidal datums | NOAA CO-OPS |
| Wave records | NOAA NDBC |
| Norwegian 1 m terrain model | Kartverket (https://hoydedata.no), WCS `wcs.geonorge.no/skwms1/wcs.hoyde-dtm-nhm-25833` |

## Licence

MIT (see `LICENSE`). If you use this code, please cite the paper.
