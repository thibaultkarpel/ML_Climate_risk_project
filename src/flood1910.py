"""Part 3: the frozen base model applied to the January–February 1910 Seine flood at Paris-Austerlitz (Section 5.5)."""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import MODEL_COLOR, RAW_DIR, TEXT2
from .data import split_of
from .features import add_model_columns, month_terms
from .plots import _finish

FILE_1910 = RAW_DIR / "verification_crue_1910 (1)" / "verification_1910.csv"
PARIS = "F7000001"


def load_1910():
    """The supplied file: target, the seven flow/season predictors and the two quality flags."""
    v = pd.read_csv(FILE_1910, encoding="utf-8-sig", parse_dates=["date"])
    v["good"] = v.usable & v.inputs_all_good          # validated target and seven validated input days
    return v


def monthly_rain(rain, links, site=PARIS):
    """Mean daily rain (mm) per calendar month at the site's station, over the training period (1995–2014)."""
    st = links.set_index("code_site").num_poste[site]
    r = rain[(rain.num_poste == st) & (split_of(rain.date) == "train")].dropna(subset=["rr_mm"])
    return r.groupby(r.date.dt.month).rr_mm.mean()


def frame_1910(v, clim, q_med, thr):
    """Model frame for 1910: rain replaced by the monthly climatology, then `rain_lag2` and `rain_sum7` built as in
    the project (rain dated t−2, sum of the 7 days t−8 … t−2); kriged rain and upstream discharge do not exist."""
    f = v.rename(columns={"target_q_m3s": "q_m3s"}).assign(code_site=PARIS)
    day_rain = lambda lag: clim.reindex((f.date - pd.Timedelta(days=lag)).dt.month).to_numpy()
    f["rain_lag2"] = day_rain(2)
    f["rain_sum7"] = sum(day_rain(l) for l in range(2, 9))
    for c in ["krain_lag2", "krain_sum7", "up_lag1", "up_lag2"]:
        f[c] = np.nan
    s, c = month_terms(f.date)
    assert np.allclose(s, f.month_sin) and np.allclose(c, f.month_cos)     # same season terms as the supplied file
    return add_model_columns(f, q_med, thr)


def scores(f, preds):
    """MAE and RMSE (m³/s) and skill vs persistence, on the good-quality rows and on the whole flood."""
    rows = []
    for subset, m in [("good-quality rows", f.good.to_numpy()), ("whole flood (exploratory)", np.ones(len(f), bool))]:
        obs = f.q_m3s.to_numpy()[m]
        mae = {n: np.mean(np.abs(p[m] - obs)) for n, p in preds.items()}
        rmse = {n: np.sqrt(np.mean((p[m] - obs) ** 2)) for n, p in preds.items()}
        for n in preds:
            rows.append(dict(subset=subset, days=int(m.sum()), model=n, MAE=mae[n], RMSE=rmse[n],
                             skill_MAE=1 - mae[n] / mae["Persistence"], skill_RMSE=1 - rmse[n] / rmse["Persistence"]))
    return pd.DataFrame(rows)


def plot_1910(f, preds, u95):
    """Observed discharge, persistence and model forecasts; days with doubtful data shaded."""
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 4.8), sharex=True, gridspec_kw=dict(height_ratios=[2.4, 1]))
    for d in f.date[~f.good]:
        for a in (ax, ax2):
            a.axvspan(d - pd.Timedelta(hours=12), d + pd.Timedelta(hours=12), color="#eeeeee", lw=0, zorder=0)
    ax.plot(f.date, f.q_m3s, color="black", lw=2.4, label="Observed (archive)")
    for n, p in preds.items():
        ax.plot(f.date, p, color=MODEL_COLOR[n], lw=1.6, ls="--" if n == "Persistence" else "-", label=n)
        if n != "Persistence":
            ax2.plot(f.date, p - f.q_m3s, color=MODEL_COLOR[n], lw=1.6)
    ax2.plot(f.date, preds["Persistence"] - f.q_m3s, color=MODEL_COLOR["Persistence"], lw=1.6, ls="--")
    ax.axhline(u95, color=TEXT2, lw=0.8, ls=":")
    ax.text(f.date.iloc[-1], u95, "u95 (training) ", va="bottom", ha="right", fontsize=8, color=TEXT2)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax2.axhline(0, color=TEXT2, lw=0.8)
    ax.set_ylabel("Discharge (m³/s)"); ax2.set_ylabel("Forecast − observed")
    ax.legend(loc="upper right", ncol=2)
    ax.set_title("Figure 5.2 — January–February 1910 at Paris-Austerlitz: base model frozen, rain = monthly mean"
                 "\n(grey: target or one of the 7 input days not of good quality)", loc="left")
    _finish(fig, "5.2")
