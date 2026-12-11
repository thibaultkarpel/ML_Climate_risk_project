# Flood hazard in the Seine basin — data challenge

Machine Learning for Climate Risk. Can unusually high river discharge be anticipated from past observations, and how does
it combine with mapped exposure?

- **Part 1**: forecast the daily discharge of five Seine-basin gauges (persistence, elastic net, random forest, XGBoost).
- **Part 2**: detect days above the site's 95th / 99th percentile, scored by flood episode.
- **Part 3**: buildings, shops and public facilities of Paris 13e inside the 1910 flood envelope; test of the Part 1 model on the 1910 flood.

## Layout

| Path | Content |
|---|---|
| `analysis.ipynb` | the analysis, fully executed (audit, exploration, Parts 1–3) |
| `src/` | all functions used by the notebook (one module per topic, see `src/__init__.py`) |
| `results/` | written by the notebook: `tables/` (CSV), `figures/` (PDF, PNG; `*_report.pdf` without titles, for the report), `models/` and `cache/` (not versioned) |
| `report/v2/` | the report: `build_tables.py` turns `results/tables` into LaTeX tables; figures are read from `results/figures` |
| `report/v1/` | first report (frozen) |
| `project.ipynb` | the subject |
| `flood_utils.py`, `prepare_data.py` | supplied by the course (cross-checks; how the processed data were built) |
| `data-processed/`, `data-raw/` | data, **not versioned** (see below) |

## Setup (Python 3.12, Mac or Windows)

```bash
python3.12 -m venv .venv                      # Windows: py -3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name climate-risk --display-name "climate-risk (.venv 3.12)"
```

On Mac, XGBoost also needs the OpenMP runtime: `brew install libomp`.

Then open `analysis.ipynb`, select the kernel *climate-risk (.venv 3.12)* and run all cells: about 10 minutes the first
time. The slow steps (model selection, fits, bootstraps) are cached in `results/cache/`, so later runs take about a
minute. The cache key covers the cached function and its arguments, not the functions it calls: after changing code in
`src/`, start Jupyter with `REFIT=1` (or delete `results/cache/`) to recompute everything.

## Data

Not in the repository. Place them as follows:

- `data-processed/`: the processed tables supplied with the subject.
- `data-raw/weather_77.csv.gz`: Météo-France daily file for Seine-et-Marne (URL and checksum in `data-processed/manifest.json`; downloaded by `src/data.py` if missing).
- `data-raw/upstream/`: Hub'Eau discharge of the upstream gauges (downloaded by `src/upstream.py` if missing).
- `data-raw/data_partie3_paris 2/` and `data-raw/verification_crue_1910 (1)/`: Part 3 data supplied by the course.

## Report

```bash
.venv/bin/python report/v2/build_tables.py      # tables from results/tables
cd report/v2 && tectonic report.tex             # https://tectonic-typesetting.github.io
```
