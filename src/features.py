"""Model panel (Section 2.1): lagged predictors at the forecast origin, model-scale columns, leakage test, splits."""
import numpy as np
import pandas as pd

from .config import RAW_FEATURES, REQUIRED, SITE_ORDER, SITE_SHORT, SPLITS
from .data import split_of

PANEL_SITES = sorted(SITE_ORDER)        # row order of the panel: site code, then date


def _roll(W, shift, window, min_periods):
    return W.shift(shift).rolling(window, min_periods=min_periods).mean()


def month_terms(dates):
    """Seasonality as in the subject's verification file: angle 2π·month/12."""
    m = pd.DatetimeIndex(dates).month.to_numpy()
    return np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)


def build_panel(q, rain, links, rain_krig, up_idx, start="1995-01-01", end="2024-12-31", kq=1, kr=2):
    """One row per site and calendar day with the predictors known at 00:00 on that day.
    kq = lag of the latest flow known at the origin (1: Q(t−1)), applied to the local and the upstream discharge;
    kr = lag of the latest rain day (2: RR dated t−2). `up_idx`: upstream index (Section 1.7, long table).
    Lags and rolling windows are computed on wide (day × site) tables, all sites at once."""
    days = pd.date_range(start, end, freq="D")
    n, k = len(days), len(PANEL_SITES)
    idx = pd.MultiIndex.from_product([PANEL_SITES, days], names=["code_site", "date"])
    qi = q.set_index(["code_site", "date"])[["q_m3s", "q_reported_m3s"]].reindex(idx)
    wide = lambda v: pd.DataFrame(np.asarray(v, float).reshape(k, n).T, index=days)       # long (site-major) -> wide
    long = lambda W: W.to_numpy().T.ravel()                                              # wide -> long
    station = links.set_index("code_site").num_poste.reindex(PANEL_SITES)
    rr = rain.pivot(index="date", columns="num_poste", values="rr_mm").reindex(index=days, columns=station.to_numpy())
    rk = rain_krig.pivot(index="date", columns="code_site", values="rr_krig").reindex(index=days, columns=PANEL_SITES)
    U = up_idx.pivot(index="date", columns="code_site", values="up").reindex(index=days, columns=PANEL_SITES)
    Q = wide(qi.q_m3s)
    cols = {"code_site": np.repeat(PANEL_SITES, n), "date": np.tile(days, k),
            "q_m3s": qi.q_m3s.to_numpy(), "q_reported_m3s": qi.q_reported_m3s.to_numpy(),
            "num_poste": np.repeat(station.to_numpy(), n), "rr_mm": long(rr), "rr_krig": long(rk)}
    for lag in (1, 2, 7):
        cols[f"q_lag{lag}"] = long(Q.shift(lag + kq - 1))
    cols["q_mean7"] = long(_roll(Q, kq, 7, 7))
    cols["up_lag1"], cols["up_lag2"] = long(U.shift(kq)), long(U.shift(kq + 1))      # upstream index, same lag as Q
    for W, pre in [(rr, "rain"), (rk, "krain")]:                          # station proxy and kriged rainfall
        W = pd.DataFrame(W.to_numpy(float), index=days)
        cols[f"{pre}_lag2"] = long(W.shift(kr))
        cols[f"{pre}_sum7"] = long(_roll(W, kr, 7, 6) * 7)
    p = pd.DataFrame(cols)
    p["month_sin"], p["month_cos"] = month_terms(p.date)
    p["split"] = split_of(p.date)
    return p


def add_model_columns(p, q_med, thr):
    """Join the frozen training median and thresholds, then add the model-scale columns (log-normalised flows,
    log rain, threshold gaps, labels, site indicators, evaluable flag)."""
    p = p.join(q_med, on="code_site").join(thr, on="code_site")
    qm = p.q_med.to_numpy()
    lnorm = lambda x: np.log1p(x / qm)
    new = {"y": lnorm(p.q_m3s.to_numpy())}
    for c in ["q_lag1", "q_lag2", "q_lag7", "q_mean7"]:
        new["l" + c] = lnorm(p[c].to_numpy())
    new["lq_change1"] = new["lq_lag1"] - new["lq_lag2"]
    lup1, lup2 = np.log1p(p.up_lag1.to_numpy()), np.log1p(p.up_lag2.to_numpy())
    new["lup_lag1"], new["lup_change1"] = lup1, lup1 - lup2
    new["lup_rel1"] = lup1 - new["lq_lag1"]                    # upstream relative to local, both log-normalised
    for c in ["rain_lag2", "rain_sum7", "krain_lag2", "krain_sum7"]:
        new["l" + c] = np.log1p(p[c].to_numpy())
    q_obs = p.q_m3s.to_numpy()
    for k in (95, 99):
        u = p[f"u{k}"].to_numpy()
        new[f"lu{k}"] = lnorm(u)
        new[f"gap{k}"] = new["lq_lag1"] - new[f"lu{k}"]          # log distance of yesterday's flow to the threshold
        new[f"y{k}"] = np.where(np.isnan(q_obs), np.nan, (q_obs > u).astype(float))
    new["site_cat"] = pd.Categorical(p.code_site, categories=SITE_ORDER)
    for s in SITE_ORDER:
        new[f"is_{s}"] = (p.code_site.to_numpy() == s).astype(float)
    p = pd.concat([p, pd.DataFrame(new, index=p.index)], axis=1)
    p["evaluable"] = p[REQUIRED].notna().all(axis=1)
    return p


class PanelFactory:
    """Builds model panels for other information sets (kq, kr) and/or other discharge records,
    with the baseline inputs, median and thresholds as defaults."""

    def __init__(self, q, rain, links, rain_krig, up_idx, q_med, thr):
        self.q, self.rain, self.links, self.rain_krig, self.up_idx = q, rain, links, rain_krig, up_idx
        self.q_med, self.thr = q_med, thr

    def __call__(self, kq=1, kr=2, q_in=None, q_med=None, thr=None):
        p = build_panel(self.q if q_in is None else q_in, self.rain, self.links, self.rain_krig, self.up_idx, kq=kq, kr=kr)
        return add_model_columns(p, self.q_med if q_med is None else q_med, self.thr if thr is None else thr)


def leakage_test(q, rain, links, rain_krig, up_idx, panel, D="2016-06-02"):
    """Table 2.1: predictors that change when Q(D), the upstream index of D, RR(D) and RR(D−1) are corrupted."""
    D = pd.Timestamp(D)
    q_mod, rain_mod, rk_mod, up_mod = q.copy(), rain.copy(), rain_krig.copy(), up_idx.copy()
    up_mod.loc[up_mod.date.eq(D), "up"] = 1e3
    q_mod.loc[q_mod.date.eq(D), "q_m3s"] = 1e6
    rain_mod.loc[rain_mod.date.isin([D, D - pd.Timedelta(days=1)]), "rr_mm"] = 1e3
    rk_mod.loc[rk_mod.date.isin([D, D - pd.Timedelta(days=1)]), "rr_krig"] = 1e3
    pert = build_panel(q_mod, rain_mod, links, rk_mod, up_mod)
    rows = []
    for offset in [0, 1, 2, 3]:
        day = D + pd.Timedelta(days=offset)
        a = panel.loc[panel.date.eq(day), RAW_FEATURES].reset_index(drop=True)
        b = pert.loc[pert.date.eq(day), RAW_FEATURES].reset_index(drop=True)
        changed = [c for c in RAW_FEATURES if not a[c].equals(b[c])]
        rows.append(dict(target_day=f"D{offset:+d}" if offset else "D (target day)", features_changed=", ".join(changed) or "none"))
    leak = pd.DataFrame(rows)
    assert leak.features_changed.iloc[0] == "none", "Leakage: a predictor of day D uses data from day D or rain dated D-1"
    return leak


def coverage_table(panel):
    """Table 2.2: evaluable rows per site and period, high days and rain / upstream availability."""
    cov = (panel.assign(valid=panel.y.notna(), high=panel.q_m3s > panel.u95, rain_ok=panel.lrain_sum7.notna(),
                        krain_ok=panel.lkrain_sum7.notna(), up_ok=panel.lup_change1.notna())
           .assign(high_eval=lambda d: d.high & d.evaluable, rain_eval=lambda d: d.rain_ok & d.evaluable,
                   krain_eval=lambda d: d.krain_ok & d.evaluable, up_eval=lambda d: d.up_ok & d.evaluable)
           .groupby(["code_site", "split"])
           .agg(calendar_days=("date", "size"), valid_target=("valid", "sum"), evaluable=("evaluable", "sum"),
                high_days_valid=("high", "sum"), high_days_evaluable=("high_eval", "sum"), with_rain=("rain_eval", "sum"),
                with_krain=("krain_eval", "sum"), with_up=("up_eval", "sum"))
           .reset_index())
    cov["excluded_of_valid"] = 1 - cov.evaluable / cov.valid_target
    cov["station_rain_available"] = cov.with_rain / cov.evaluable
    cov["kriged_rain_available"] = cov.with_krain / cov.evaluable
    cov["upstream_available"] = cov.with_up / cov.evaluable
    cov["site"] = cov.code_site.map(SITE_SHORT)
    cov["split"] = pd.Categorical(cov.split, SPLITS)
    site_rank = {c: i for i, c in enumerate(SITE_ORDER)}
    return cov.sort_values(["split", "code_site"], key=lambda s: s.map(site_rank) if s.name == "code_site" else s)


def missing_table(panel, up_idx):
    """Table 2.2b: share of calendar days without a usable value, per site, variable and period (NaN: no upstream gauge)."""
    p = panel[["code_site", "date", "split", "q_m3s", "rr_mm", "rr_krig"]].merge(
        up_idx[["code_site", "date", "up"]], on=["code_site", "date"], how="left", validate="one_to_one")
    names = {"q_m3s": "discharge", "rr_mm": "station rain", "rr_krig": "kriged rain", "up": "upstream discharge"}
    m = p[list(names)].isna().groupby([p.code_site, p.split]).mean().rename(columns=names).unstack("split")
    m = m.reindex(index=SITE_ORDER, columns=pd.MultiIndex.from_product([names.values(), SPLITS]))
    no_gauge = ~m.index.isin(up_idx.dropna(subset=["up"]).code_site.unique())
    m.loc[no_gauge, "upstream discharge"] = np.nan
    m.columns = [f"{v} ({s})" for v, s in m.columns]
    return m.reset_index().assign(site=lambda d: d.code_site.map(SITE_SHORT))[["code_site", "site", *m.columns]]


def split_frames(panel, persistence=True):
    """Evaluable train / validation / test rows (copies), with the persistence forecast Q(t−1)."""
    frames = [panel.loc[panel.evaluable & panel.split.eq(sp)].copy() for sp in SPLITS]
    if persistence:
        for f in frames:
            f["pred_pers"] = f.q_lag1
    return frames
