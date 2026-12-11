"""Small transparent helpers for the student notebook, not a project solution."""
from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = ["q_lag1", "q_lag2", "q_lag7", "q_mean7", "q_change1", "rain_lag2", "rain_sum7", "month_sin", "month_cos"]


def load_panel(folder):
    folder = Path(folder)
    q = pd.read_csv(folder / "discharge_daily.csv", parse_dates=["date"], dtype={"code_site": str})
    rain = pd.read_csv(folder / "rainfall_daily.csv", parse_dates=["date"], dtype={"num_poste": str})
    links = pd.read_csv(folder / "site_rainfall_links.csv", dtype={"num_poste": str, "code_site": str})
    if q.duplicated(["code_site", "date"]).any() or rain.duplicated(["num_poste", "date"]).any():
        raise ValueError("Nonunique time series")
    index = pd.MultiIndex.from_product([sorted(q.code_site.unique()), pd.date_range("1995-01-01", "2024-12-31")], names=["code_site", "date"])
    panel = q.set_index(["code_site", "date"]).reindex(index).reset_index()
    panel = panel.merge(links, on="code_site", validate="many_to_one")
    panel = panel.merge(rain[["num_poste", "date", "rr_mm"]], on=["num_poste", "date"], how="left", validate="many_to_one")
    parts = []
    for _, part in panel.groupby("code_site", sort=True):
        part = part.sort_values("date").copy()
        for lag in [1, 2, 7]:
            part[f"q_lag{lag}"] = part.q_m3s.shift(lag)
        part["q_mean7"] = part.q_m3s.shift(1).rolling(7, min_periods=7).mean()
        part["q_change1"] = part.q_lag1 - part.q_lag2
        # RR dated d measures 06:00 d to 06:00 d+1: two-day lag at 00:00 origin.
        part["rain_lag2"] = part.rr_mm.shift(2)
        part["rain_sum7"] = part.rr_mm.shift(2).rolling(7, min_periods=7).sum()
        part["month_sin"] = np.sin(2 * np.pi * part.date.dt.month / 12)
        part["month_cos"] = np.cos(2 * np.pi * part.date.dt.month / 12)
        part["split"] = np.select([part.date < "2015-01-01", part.date < "2020-01-01"], ["train", "validation"], default="test")
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def fit_thresholds(panel):
    train = panel.loc[panel.split.eq("train")]
    counts = train.groupby("code_site").q_m3s.count()
    if (counts < 1000).any():
        raise ValueError("Insufficient training discharge for quantiles")
    return train.groupby("code_site").q_m3s.quantile([0.95, 0.99]).unstack().rename(columns={0.95: "u95", 0.99: "u99"})


def add_labels(panel, thresholds):
    result = panel.merge(thresholds, left_on="code_site", right_index=True, validate="many_to_one")
    for suffix in ["95", "99"]:
        result["y" + suffix] = (result.q_m3s > result["u" + suffix]).astype(float).where(result.q_m3s.notna())
    return result


def persistence_metrics(panel):
    rows = []
    for (code, split), group in panel.groupby(["code_site", "split"]):
        valid = group.dropna(subset=["q_m3s", "q_lag1", "y99"])
        if valid.empty:
            continue
        error = valid.q_lag1 - valid.q_m3s
        truth, prediction = valid.y99.eq(1), valid.q_lag1.gt(valid.u99)
        tp, fp, fn = (truth & prediction).sum(), (~truth & prediction).sum(), (truth & ~prediction).sum()
        rows.append(dict(code_site=code, split=split, n=len(valid), positives=int(truth.sum()),
                         mae=float(error.abs().mean()), rmse=float(np.sqrt((error ** 2).mean())),
                         precision=tp / (tp + fp) if tp + fp else np.nan,
                         recall=tp / (tp + fn) if tp + fn else np.nan))
    return pd.DataFrame(rows)
