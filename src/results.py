"""Results written by analysis.ipynb and read by the report and the 1910 test: tables (CSV), fitted models (joblib),
and a cache of the slow steps (model selection, fits, bootstraps).

Caching: `cached(fn)(args)` stores the result in results/cache/ keyed by fn's source code and a hash of its arguments.
A second run of the notebook reads the cache (about a minute instead of ten). The key does not see changes in the
functions that `fn` calls: after editing such code, run with the environment variable REFIT=1 (or delete
results/cache/) to recompute everything."""
import os

import joblib
import pandas as pd

from .config import RESULTS

REFIT = os.environ.get("REFIT") == "1"
_memory = joblib.Memory(RESULTS / "cache", verbose=0)
if REFIT:
    _memory.clear(warn=False)


def cached(fn):
    """fn wrapped by the results/cache/ disk cache."""
    return _memory.cache(fn)


def save_table(df, name, index=False):
    """Write results/tables/<name>.csv and return the frame unchanged (so a cell can save and display it)."""
    out = RESULTS / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=index)
    return df


def load_table(name):
    return pd.read_csv(RESULTS / "tables" / f"{name}.csv")


def save_model(obj, name):
    """Persist a fitted model (or a small dict of models and settings) to results/models/<name>.joblib."""
    out = RESULTS / "models"
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, out / f"{name}.joblib")


def load_model(name):
    return joblib.load(RESULTS / "models" / f"{name}.joblib")
