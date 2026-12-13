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
| `flood_utils.py` | supplied by the course (used for two cross-checks) |
| `data-processed/`, `data-raw/` | data (see below) |

## Run the notebook

1. Clone or download the repository (about 30 MB of data included).
2. Open `analysis.ipynb` (VS Code or Jupyter) with any **Python 3.12 or later** kernel and click **Run All**.

The first cell checks the packages. If the kernel does not have the versions of `requirements.txt`, it installs them in
`.packages/`, inside the project, without touching your own environment (a few minutes and an internet connection, once).
The analysis then takes about 10 minutes; the saved outputs can also be read without running anything.

Slow steps are cached in `results/cache/`, so later runs take about a minute. The cache key covers the cached function
and its arguments, not the functions it calls: after changing code in `src/`, start Jupyter with `REFIT=1` (or delete
`results/cache/`) to recompute everything.

## Data

Everything the notebook reads is in the repository.

- `data-processed/`: the processed tables supplied with the subject (Hub'Eau, Météo-France, IGN; sources in `manifest.json`).
- `data-raw/weather_77.csv.gz`: Météo-France daily file for Seine-et-Marne.
- `data-raw/upstream/`: Hub'Eau discharge of the upstream gauges.
- `data-raw/data_partie3_paris 2/`: Part 3 data supplied by the course, 13th arrondissement only. Producers and licences: `SOURCES.md` in that folder.
- `data-raw/verification_crue_1910 (1)/`: the 1910 flood, supplied by the course.

## Report

```bash
python report/v2/build_tables.py                # tables from results/tables
cd report/v2 && tectonic report.tex             # https://tectonic-typesetting.github.io
```
