"""Part 1 regressors: elastic net, random forest and XGBoost on log-normalised flows (Sections 2.3–2.8).

Every model predicts the change of log flow, d = y − lq_lag1 with y = log(1 + Q / median), and the forecast is
lq_lag1 + d̂. A tree model then predicts a change rather than a level, so its forecast is not capped by the
largest flow seen in training (it matters for 1910). For the linear model the two forms are equivalent.
"""
import warnings
from dataclasses import dataclass, field
from itertools import product

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from .config import ABLATION_SETS, EN_GRID, INFO_VARIANTS, REG_MODELS, RF_GRID, RF_TREES, SITE_DUM, SITE_ORDER, SITE_SHORT, XGB_FIXED, XGB_GRID
from .metrics import pooled, regression_scores, site_errors, to_flow

LEARNED = REG_MODELS[1:]


# ------------------------------------------------------------------ building blocks
def change(frame):
    """Training target: change of log-normalised flow from t−1 to t."""
    return (frame.y - frame.lq_lag1).to_numpy()


def linear_pipeline(features, estimator):
    """Median imputation and standardisation of `features`, unscaled non-redundant missing indicators, one-hot site, then `estimator`."""
    ind_feats = [f for f in features if f != "lup_rel1"]    # missing iff lup_lag1 is missing (lq_lag1 is always present)
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), features),
        ("miss", MissingIndicator(features="missing-only", error_on_new=False), ind_feats),
        ("site", OneHotEncoder(handle_unknown="ignore"), ["code_site"]),
    ])
    return make_pipeline(pre, estimator)


def tree_cols(feats):
    """Tree models see the predictors (missing values kept) and one-hot site indicators."""
    return feats + SITE_DUM


def make_model(name, feats, params):
    if name == "Elastic net":
        return linear_pipeline(feats, ElasticNet(max_iter=20000, **params))
    if name == "Random forest":
        return RandomForestRegressor(**RF_TREES, n_jobs=-1, random_state=0, **params)
    return XGBRegressor(**XGB_FIXED, **params)


def _X(name, frame, feats):
    return frame if name == "Elastic net" else frame[tree_cols(feats)]


def predict_log(name, model, frame, feats):
    """Forecast of log-normalised flow y(t)."""
    return frame.lq_lag1.to_numpy() + model.predict(_X(name, frame, feats))


def smearing(frame, ylog):
    """Duan's smearing factor for the log back-transform, estimated on training residuals."""
    return float(np.mean(np.exp(frame.y.to_numpy() - ylog)))


# ------------------------------------------------------------------ selection on validation
def _score(va, ylog):
    f = to_flow(ylog, va)
    return pooled(va, f), pooled(va, f, "nMAE_high")


def select(tr, va, feats):
    """Hyperparameters of each learned model, chosen on validation nMAE (all days, equal site weights).
    XGBoost is fitted once per configuration with the largest number of trees; smaller numbers are read from
    the first trees of that fit (identical to refitting, as boosting adds trees in sequence)."""
    d_tr, grids, params = change(tr), {}, {}
    rows = []
    for a, l1 in product(*EN_GRID.values()):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            m = make_model("Elastic net", feats, dict(alpha=a, l1_ratio=l1)).fit(tr, d_tr)
        rows.append(dict(alpha=a, l1_ratio=l1, converged=not any(issubclass(x.category, ConvergenceWarning) for x in w), **dict(zip(["val_nMAE", "val_nMAE_high"], _score(va, predict_log("Elastic net", m, va, feats))))))
    grids["Elastic net"] = pd.DataFrame(rows).sort_values("val_nMAE")
    rows = []
    for mf, msl in product(*RF_GRID.values()):
        m = make_model("Random forest", feats, dict(max_features=mf, min_samples_leaf=msl)).fit(tr[tree_cols(feats)], d_tr)
        rows.append(dict(max_features=mf, min_samples_leaf=msl, **dict(zip(["val_nMAE", "val_nMAE_high"], _score(va, predict_log("Random forest", m, va, feats))))))
    grids["Random forest"] = pd.DataFrame(rows).sort_values("val_nMAE")
    rows, n_max = [], max(XGB_GRID["n_estimators"])
    for lr, depth, mcw in product(XGB_GRID["learning_rate"], XGB_GRID["max_depth"], XGB_GRID["min_child_weight"]):
        m = make_model("XGBoost", feats, dict(learning_rate=lr, max_depth=depth, min_child_weight=mcw, n_estimators=n_max))
        m.fit(tr[tree_cols(feats)], d_tr)
        for n in XGB_GRID["n_estimators"]:
            ylog = va.lq_lag1.to_numpy() + m.predict(va[tree_cols(feats)], iteration_range=(0, n))
            rows.append(dict(learning_rate=lr, max_depth=depth, min_child_weight=mcw, n_estimators=n,
                             **dict(zip(["val_nMAE", "val_nMAE_high"], _score(va, ylog)))))
    grids["XGBoost"] = pd.DataFrame(rows).sort_values("val_nMAE")
    for name, g in grids.items():
        best = (g.loc[g.converged] if "converged" in g else g).iloc[0]      # best configuration whose solver converged
        best = best.drop(["val_nMAE", "val_nMAE_high", "converged"], errors="ignore").to_dict()
        params[name] = {k: (int(v) if k in ("max_depth", "min_child_weight", "n_estimators", "min_samples_leaf") else float(v))
                        for k, v in best.items()}
    return grids, params


# ------------------------------------------------------------------ fitted models
@dataclass
class Regressors:
    """The three learned models fitted on one feature set; calling it returns forecasts in m³/s per model."""
    feats: list
    params: dict
    models: dict = field(default_factory=dict)
    smear: dict = field(default_factory=dict)          # back-transform factor per model (1 = median, no correction)

    def log(self, frame):
        return {n: predict_log(n, m, frame, self.feats) for n, m in self.models.items()}

    def __call__(self, frame):
        out = {"Persistence": frame.q_lag1.to_numpy()}
        out.update({n: to_flow(v, frame, self.smear.get(n, 1.0)) for n, v in self.log(frame).items()})
        return out


def fit(train, feats, params, smear=None):
    """Fit the learned models with fixed hyperparameters. `smear`: {model: bool}, whether to apply Duan's factor."""
    r = Regressors(feats, params)
    d = change(train)
    for n in LEARNED:
        r.models[n] = make_model(n, feats, params[n]).fit(_X(n, train, feats), d)
    if smear:
        ylog = r.log(train)
        r.smear = {n: smearing(train, ylog[n]) for n, use in smear.items() if use}
    return r


def back_transform_check(r, tr, va):
    """Median back-transform vs Duan's smearing, validation errors per model (the forest is excluded: its
    in-sample residuals are near zero, so a training-based factor would be meaningless). Returns the table and
    the choice {model: use smearing}."""
    ylog_tr, ylog_va = r.log(tr), r.log(va)
    rows = []
    for n in ["Elastic net", "XGBoost"]:
        S = smearing(tr, ylog_tr[n])
        for label, f in [("median (no correction)", 1.0), ("smearing", S)]:
            e = site_errors(va, to_flow(ylog_va[n], va, f))
            rows.append(dict(model=n, back_transform=label, factor=f, val_nMAE=e.nMAE.mean(), val_nbias=e.nbias.mean(),
                             val_nMAE_high=e.nMAE_high.mean(), val_nbias_high=e.nbias_high.mean()))
    bt = pd.DataFrame(rows)
    use = {n: bt.loc[bt.model.eq(n)].sort_values("val_nMAE").iloc[0].back_transform == "smearing" for n in ["Elastic net", "XGBoost"]}
    return bt, use


# ------------------------------------------------------------------ ablation and sensitivity
def ablation(tr, va, xgb_params):
    """Validation skill of XGBoost (hyperparameters of the base set) for nested predictor sets."""
    rows = []
    base = site_errors(va, va.q_lag1)
    for name, feats in ABLATION_SETS.items():
        m = make_model("XGBoost", feats, xgb_params).fit(tr[tree_cols(feats)], change(tr))
        e = site_errors(va, to_flow(predict_log("XGBoost", m, va, feats), va))
        rows.append(dict(feature_set=name, n_predictors=len(feats), nMAE=e.nMAE.mean(), nMAE_high=e.nMAE_high.mean(),
                         skill=1 - e.nMAE.mean() / base.nMAE.mean(), skill_high=1 - e.nMAE_high.mean() / base.nMAE_high.mean(),
                         **{f"skill_high {SITE_SHORT[s].split(' –')[0]}": 1 - e.MAE_high[s] / base.MAE_high[s] for s in SITE_ORDER}))
    return pd.DataFrame(rows)


def rolling_origin(panel, feats, params, smear):
    """For each year 2015–2019, train on all earlier evaluable years and score that year (skill vs persistence)."""
    dev = panel.loc[panel.evaluable & panel.split.ne("test")]
    rows = []
    for Y in range(2015, 2020):
        trn, tst = dev.loc[dev.date.dt.year < Y], dev.loc[dev.date.dt.year == Y]
        preds = fit(trn, feats, params, smear)(tst)
        base = pooled(tst, tst.q_lag1)
        rows.append(dict(year=Y, persistence_nMAE=base, **{n: 1 - pooled(tst, preds[n]) / base for n in LEARNED}))
    return pd.DataFrame(rows)


def info_sensitivity(make_panel, panel, feats, params, smear):
    """Test errors under other information sets (publication delay, longer lead), on the rows evaluable in all."""
    pans = {n: make_panel(kq, kr) for n, (kq, kr, _) in INFO_VARIANTS.items()}
    for p_ in pans.values():
        assert p_[["code_site", "date"]].equals(panel[["code_site", "date"]])
    common = np.logical_and.reduce([p_.evaluable.to_numpy() for p_ in pans.values()]) & panel.split.eq("test").to_numpy()
    res = []
    for n, p_ in pans.items():
        r = fit(p_.loc[p_.evaluable & p_.split.eq("train")], feats, params, smear)
        f_ = p_.loc[common]
        res.append(regression_scores(f_, r(f_)).assign(variant=n, lead_days=INFO_VARIANTS[n][2]))
    res = pd.concat(res, ignore_index=True)[["variant", "lead_days", "model", "nMAE", "nMAE_high", "skill", "skill_high"]]
    return res, int(common.sum())


# ------------------------------------------------------------------ test tables
def test_tables(te, preds):
    """Test errors. `preds`: {feature set: {model: forecast in m³/s}}. Returns per-site MAE/RMSE (m³/s) and the
    pooled table: normalised errors averaged with equal site weights (all days / median, high-flow days / u95) and
    skill = 1 − nMAE / nMAE(persistence)."""
    per_site, pooled_rows = [], []
    base = site_errors(te, te.q_lag1)
    for fs, pr in preds.items():
        for n, p_ in pr.items():
            if n == "Persistence" and fs != next(iter(preds)):
                continue
            e = site_errors(te, p_)
            label = n if n == "Persistence" else f"{n} ({fs.lower()})"
            per_site.append(e[["n", "n_high", "MAE", "RMSE", "MAE_high", "RMSE_high"]].assign(model=label))
            pooled_rows.append(dict(features="–" if n == "Persistence" else fs, model=n, nMAE=e.nMAE.mean(), nRMSE=e.nRMSE.mean(),
                                    nMAE_high=e.nMAE_high.mean(), nRMSE_high=e.nRMSE_high.mean(),
                                    skill=1 - e.nMAE.mean() / base.nMAE.mean(), skill_high=1 - e.nMAE_high.mean() / base.nMAE_high.mean()))
    per_site = pd.concat(per_site).reset_index()
    per_site["site"] = per_site.code_site.map(SITE_SHORT)
    return per_site, pd.DataFrame(pooled_rows)


def skill_by_availability(te, preds):
    """Skill over persistence at each site, on the test days with and without (a) station rain, (b) upstream discharge."""
    err = {(fs, n): (te.q_m3s - p_).abs() for fs, pr in preds.items() for n, p_ in pr.items() if n != "Persistence"}
    pers, high, rows = (te.q_m3s - te.q_lag1).abs(), te.q_m3s > te.u95, []
    has = {"station rain": te.lrain_lag2.notna() & te.lrain_sum7.notna(), "upstream discharge": te.lup_change1.notna()}
    for name, ok in has.items():
        for s in SITE_ORDER:
            for lab, m in (("available", ok), ("missing", ~ok)):
                m = m & te.code_site.eq(s)
                if not m.any():
                    continue
                h = m & high
                rows += [dict(input=name, site=SITE_SHORT[s], status=lab, days=int(m.sum()), high_days=int(h.sum()), features=fs, model=n,
                              skill=1 - e[m].mean() / pers[m].mean(), skill_high=1 - e[h].mean() / pers[h].mean() if h.any() else np.nan)
                         for (fs, n), e in err.items()]
    return pd.DataFrame(rows)
