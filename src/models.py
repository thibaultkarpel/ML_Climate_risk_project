"""Part 1 models: pipelines, hyperparameter selection on validation, refits, sensitivity runs and importance."""
import hashlib
from dataclasses import dataclass, field
from itertools import product

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (ABLATION_SETS, ALL, FEATURE_GROUP, HGB_GRID, INFO_VARIANTS, MODELS, RF_GRID, RF_TREES, RIDGE_ALPHAS,
                     SITE_DUM, SITE_ORDER, SITE_SHORT)
from .metrics import pooled, regression_scores, site_errors, to_flow


# ------------------------------------------------------------------ building blocks
def linear_pipeline(features, estimator):
    """Median imputation (+ missing indicators) and standardisation of `features`, one-hot site, then `estimator`."""
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), features),
        ("site", OneHotEncoder(handle_unknown="ignore"), ["code_site"]),
    ])
    return make_pipeline(pre, estimator)


def hgb_regressor(**kw):
    return HistGradientBoostingRegressor(early_stopping=False, random_state=0, categorical_features="from_dtype", **kw)


def staged_at(model, X, stages, proba=False):
    """Predictions of a boosting model after each iteration count in `stages`. Without subsampling or early
    stopping, the first m trees of a longer fit are the trees of an m-iteration fit, so this equals refitting."""
    it = model.staged_predict_proba(X) if proba else model.staged_predict(X)
    out, want = {}, set(stages)
    for i, v in enumerate(it, 1):
        if i in want:
            out[i] = v[:, 1] if proba else v
            if len(out) == len(want):
                break
    return out


_FIT_CACHE = {}       # main models, registered once fitted; refits on identical data reuse them


def fingerprint(frame, cols):
    """Content hash of the rows (index included) and columns a model is fitted on."""
    h = pd.util.hash_pandas_object(frame[cols], index=True).to_numpy()
    return hashlib.sha1(h.tobytes() + "|".join(cols).encode()).hexdigest()


def cached_fit(key, fit):
    """Return the registered model for `key` if any (all fits here are deterministic), else fit a new one.
    New fits are not stored, so memory holds only the registered main models."""
    return _FIT_CACHE[key] if key in _FIT_CACHE else fit()


def register(key, model):
    _FIT_CACHE[key] = model


@dataclass
class ModelSpec:
    """Everything selected on validation (Sections 2.4–2.5) that a refit needs."""
    feats: list
    hgb_params: dict
    target: str                                   # 'change' (Δ log flow) or 'level'
    alpha: float = None                           # Ridge penalty
    rf_params: dict = None                        # max_features, min_samples_leaf
    use_smear: dict = field(default_factory=lambda: {"Ridge": False, "HGB": False})

    @property
    def hgb_cols(self):
        return self.feats + ["site_cat"]

    @property
    def rf_cols(self):
        return self.feats + SITE_DUM

    def offset(self, frame, as_array=False):
        if self.target != "change":
            return 0
        return frame.lq_lag1.to_numpy() if as_array else frame.lq_lag1


def fit_hgb(train, spec, features=None, params=None):
    features = features or spec.hgb_cols
    return hgb_regressor(**(params or spec.hgb_params)).fit(train[features], train.y - spec.offset(train))


def predict_hgb(m, frame, spec, features=None):
    return m.predict(frame[features or spec.hgb_cols]) + spec.offset(frame, as_array=True)


def fit_rf(train, spec, max_features, min_samples_leaf, oob=False):
    m = RandomForestRegressor(**RF_TREES, max_features=max_features, min_samples_leaf=min_samples_leaf,
                              n_jobs=-1, random_state=0, oob_score=oob)
    return m.fit(train[spec.rf_cols], train.y - spec.offset(train))


def predict_rf(m, frame, spec):
    return m.predict(frame[spec.rf_cols]) + spec.offset(frame, as_array=True)


def smearing(train, ylog_train):
    """Duan's smearing factor for the log1p back-transform."""
    return np.mean(np.exp(train.y - ylog_train))


# ------------------------------------------------------------------ selection on validation
def hgb_grid_search(tr, va):
    """Table 2.3: HGB grid on validation (all predictors with station rain). Each configuration is fitted once
    with the largest max_iter; smaller max_iter values are read from its staged predictions."""
    X_COLS = ALL + ["site_cat"]
    iters = sorted(HGB_GRID["max_iter"])
    res = {}
    for target, lr, leaves, msl in product(HGB_GRID["target"], HGB_GRID["learning_rate"], HGB_GRID["max_leaf_nodes"],
                                           HGB_GRID["min_samples_leaf"]):
        m = hgb_regressor(learning_rate=lr, max_iter=iters[-1], max_leaf_nodes=leaves, min_samples_leaf=msl, l2_regularization=1.0)
        m.fit(tr[X_COLS], tr.y - (tr.lq_lag1 if target == "change" else 0))
        for it, yhat in staged_at(m, va[X_COLS], iters).items():
            yhat = yhat + (va.lq_lag1 if target == "change" else 0)
            res[(target, lr, it, leaves, msl)] = (pooled(va, to_flow(yhat, va)), pooled(va, to_flow(yhat, va), "nMAE_high"))
    rows = [dict(target=t, learning_rate=lr, max_iter=it, max_leaf_nodes=lv, min_samples_leaf=msl,
                 val_nMAE=res[(t, lr, it, lv, msl)][0], val_nMAE_high=res[(t, lr, it, lv, msl)][1])
            for t, lr, it, lv, msl in product(*HGB_GRID.values())]
    grid = pd.DataFrame(rows).sort_values("val_nMAE")
    best = grid.iloc[0].to_dict()
    params = dict(learning_rate=best["learning_rate"], max_iter=int(best["max_iter"]), max_leaf_nodes=int(best["max_leaf_nodes"]),
                  min_samples_leaf=int(best["min_samples_leaf"]), l2_regularization=1.0)
    return grid, best, params


def rain_ablation(tr, va, spec):
    """Table 2.4: HGB skill vs persistence for each predictor set (validation); the lowest nMAE is selected."""
    va_r = va.loc[va.lrain_sum7.notna()].copy()
    base_all, base_r = site_errors(va, va.q_lag1), site_errors(va_r, va_r.q_lag1)
    rows = []
    for name, feats in ABLATION_SETS.items():
        cols = feats + ["site_cat"]
        m = fit_hgb(tr, spec, cols)
        e = site_errors(va, to_flow(predict_hgb(m, va, spec, cols), va))
        er = site_errors(va_r, to_flow(predict_hgb(m, va_r, spec, cols), va_r))
        rows.append(dict(feature_set=name, n_features=len(cols), nMAE=e.nMAE.mean(), nMAE_high=e.nMAE_high.mean(),
                         skill_all=1 - (e.MAE / base_all.MAE).mean(), skill_high=1 - (e.MAE_high / base_all.MAE_high).mean(),
                         skill_high_station_rows=1 - (er.MAE_high / base_r.MAE_high).mean(),
                         **{f"skill_high {SITE_SHORT[s].split(' –')[0]}": 1 - e.MAE_high[s] / base_all.MAE_high[s] for s in SITE_ORDER}))
    abl = pd.DataFrame(rows)
    best_set = abl.loc[abl.nMAE.idxmin(), "feature_set"]
    return abl, best_set, len(va_r)


def ridge_search(tr, va, feats):
    """Ridge penalty α on validation; returns the grid, α and the refitted model."""
    rows = []
    for a in np.logspace(*RIDGE_ALPHAS):
        m = linear_pipeline(feats, Ridge(alpha=a)).fit(tr, tr.y)
        rows.append(dict(alpha=a, val_nMAE=pooled(va, to_flow(m.predict(va), va))))
    grid = pd.DataFrame(rows)
    alpha = grid.loc[grid.val_nMAE.idxmin(), "alpha"]
    return grid, alpha, linear_pipeline(feats, Ridge(alpha=alpha)).fit(tr, tr.y)


def rf_search(tr, va, spec):
    """Table 2.5: random-forest max_features × min_samples_leaf on validation."""
    rows = []
    for mf, msl in product(*RF_GRID.values()):
        yhat = predict_rf(fit_rf(tr, spec, mf, msl), va, spec)
        rows.append(dict(max_features=mf, min_samples_leaf=msl, val_nMAE=pooled(va, to_flow(yhat, va)),
                         val_nMAE_high=pooled(va, to_flow(yhat, va), "nMAE_high")))
    grid = pd.DataFrame(rows).sort_values("val_nMAE")
    return grid, dict(max_features=grid.iloc[0].max_features, min_samples_leaf=int(grid.iloc[0].min_samples_leaf))


def rf_validation_r2(rf, va, spec):
    """R² of the forest on the validation target (same scale as its out-of-bag R²)."""
    off = spec.offset(va)
    yv = va.y - off
    return 1 - ((yv - (predict_rf(rf, va, spec) - off)) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()


def back_transform_check(tr, va, ridge, hgb, spec):
    """Table 2.6: median back-transform vs smearing on validation. Returns the table, factors and choice."""
    frames = {"train": tr, "validation": va}
    ylog = {"Ridge": {n: ridge.predict(f) for n, f in frames.items()},
            "HGB": {n: predict_hgb(hgb, f, spec) for n, f in frames.items()}}
    smear = {n: smearing(tr, ylog[n]["train"]) for n in ylog}
    rows = []
    for name in ["Ridge", "HGB"]:
        for label, S in [("median (no correction)", 1.0), ("smearing", smear[name])]:
            e = site_errors(va, to_flow(ylog[name]["validation"], va, S))
            rows.append(dict(model=name, back_transform=label, factor_S=S, val_nMAE=e.nMAE.mean(), val_nbias=e.nbias.mean(),
                             val_nMAE_high=e.nMAE_high.mean(), val_nbias_high=e.nbias_high.mean()))
    bt = pd.DataFrame(rows)
    use = {n: bt.loc[bt.model.eq(n)].sort_values("val_nMAE").iloc[0].back_transform == "smearing" for n in ["Ridge", "HGB"]}
    return bt, smear, use


# ------------------------------------------------------------------ refits
class Forecaster:
    """Ridge, random forest and HGB with a fixed spec; calling it on a frame returns forecasts in m³/s."""

    def __init__(self, ridge, rf, hgb, spec, S_r=1.0, S_h=1.0):
        self.ridge, self.rf, self.hgb, self.spec, self.S_r, self.S_h = ridge, rf, hgb, spec, S_r, S_h

    def __call__(self, f):
        return {"Persistence": f.q_lag1.to_numpy(), "Ridge": to_flow(self.ridge.predict(f), f, self.S_r),
                "Random forest": to_flow(predict_rf(self.rf, f, self.spec), f),
                "HGB": to_flow(predict_hgb(self.hgb, f, self.spec), f, self.S_h)}

    def predict_log_hgb(self, f):
        return predict_hgb(self.hgb, f, self.spec)


def _fit_cols(spec):
    return list(dict.fromkeys(spec.feats + spec.rf_cols + ["code_site", "site_cat", "y", "lq_lag1"]))


def fit_regressors(train, spec):
    """Refit the three regressors with the selected settings (memoised on the training data)."""
    def fit():
        m_r = linear_pipeline(spec.feats, Ridge(alpha=spec.alpha)).fit(train, train.y)
        m_f, m_h = fit_rf(train, spec, **spec.rf_params), fit_hgb(train, spec)
        S_r = smearing(train, m_r.predict(train)) if spec.use_smear["Ridge"] else 1.0
        S_h = smearing(train, predict_hgb(m_h, train, spec)) if spec.use_smear["HGB"] else 1.0
        return Forecaster(m_r, m_f, m_h, spec, S_r, S_h)
    return cached_fit(_regressor_key(train, spec), fit)


def _regressor_key(train, spec):
    return ("regressors", fingerprint(train, _fit_cols(spec)), repr(spec))


def register_regressors(train, forecaster):
    """Register the main models (fitted on `train`) so that refits on identical data reuse them."""
    register(_regressor_key(train, forecaster.spec), forecaster)


def rolling_origin(panel, spec):
    """Figure 2.2: for each year 2015–2019, train on all earlier years and score that year (skill vs persistence)."""
    dev = panel.loc[panel.evaluable & panel.split.ne("test")]
    rows = []
    for Y in range(2015, 2020):
        trn, tst = dev.loc[dev.date.dt.year < Y], dev.loc[dev.date.dt.year == Y]
        fc = fit_regressors(trn, spec)
        preds = fc(tst)
        base = pooled(tst, tst.q_lag1)
        rows.append(dict(year=Y, persistence_nMAE=base, **{n: 1 - pooled(tst, preds[n]) / base for n in ["Ridge", "HGB", "Random forest"]}))
    return pd.DataFrame(rows)


def info_sensitivity(make_panel, panel, spec):
    """Table 2.9: refit under each information set and score on the test rows evaluable in all of them."""
    pans = {n: make_panel(kq, kr) for n, (kq, kr, _) in INFO_VARIANTS.items()}
    for p_ in pans.values():
        assert p_[["code_site", "date"]].equals(panel[["code_site", "date"]])
    common = np.logical_and.reduce([p_.evaluable.to_numpy() for p_ in pans.values()]) & panel.split.eq("test").to_numpy()
    res = []
    for n, p_ in pans.items():
        fc = fit_regressors(p_.loc[p_.evaluable & p_.split.eq("train")], spec)
        f_ = p_.loc[common]
        res.append(regression_scores(f_, fc(f_)).assign(variant=n, lead_days=INFO_VARIANTS[n][2]))
    res = pd.concat(res, ignore_index=True)[["variant", "lead_days", "model", "nMAE", "nMAE_high", "skill", "skill_high"]]
    return res, int(common.sum())


def spatial_holdout(tr, te, spec):
    """Table 2.10: tree models trained without one site (and without site indicators), scored on that site."""
    rows = []
    for s_out in SITE_ORDER:
        trn, tst = tr.loc[tr.code_site.ne(s_out)], te.loc[te.code_site.eq(s_out)]
        off_tr, off_te = spec.offset(trn), spec.offset(tst, as_array=True)
        m_h = hgb_regressor(**spec.hgb_params).fit(trn[spec.feats], trn.y - off_tr)
        m_f = RandomForestRegressor(**RF_TREES, n_jobs=-1, random_state=0, **spec.rf_params).fit(trn[spec.feats], trn.y - off_tr)
        S_h = smearing(trn, m_h.predict(trn[spec.feats]) + off_tr) if spec.use_smear["HGB"] else 1.0
        preds = {"Persistence": tst.q_lag1.to_numpy(),
                 "HGB, site seen": tst.pred_hgb.to_numpy(), "HGB, site held out": to_flow(m_h.predict(tst[spec.feats]) + off_te, tst, S_h),
                 "Random forest, site seen": tst.pred_rf.to_numpy(),
                 "Random forest, site held out": to_flow(m_f.predict(tst[spec.feats]) + off_te, tst)}
        base = site_errors(tst, preds["Persistence"]).iloc[0]
        for n, p_ in preds.items():
            e = site_errors(tst, p_).iloc[0]
            rows.append(dict(site=SITE_SHORT[s_out], model=n, test_rows=int(e.n), high_rows=int(e.n_high),
                             skill=1 - e.MAE / base.MAE, skill_high=1 - e.MAE_high / base.MAE_high if base.n_high else np.nan))
    holdout = pd.DataFrame(rows)
    tab = holdout.loc[holdout.model.ne("Persistence")].pivot(index="site", columns="model", values=["skill", "skill_high"])
    tab = tab.reindex([SITE_SHORT[s] for s in SITE_ORDER])
    tab.loc["Mean over sites"] = tab.mean()
    return holdout, tab


# ------------------------------------------------------------------ importance


def rf_importance(rf, va, spec):
    """Impurity (MDI, training) and permutation (MDA, validation) importance of the random forest."""
    pi = permutation_importance(rf, va[spec.rf_cols], va.y - spec.offset(va), scoring="neg_mean_absolute_error",
                                n_repeats=5, random_state=0, n_jobs=-1)
    imp = pd.DataFrame({"feature": spec.rf_cols, "MDI": rf.feature_importances_, "MDA": pi.importances_mean})
    imp["MDA share"] = imp.MDA.clip(lower=0) / imp.MDA.clip(lower=0).sum()
    return imp.sort_values("MDI")


def feature_group(f):
    return FEATURE_GROUP[f]


def test_tables(te):
    """Tables 2.6–2.7 (test): per-site errors in m³/s and pooled normalised errors; also the skill table of Figure 2.3."""
    err = {n: site_errors(te, te[c]) for n, c in MODELS.items()}
    per_site = pd.concat({n: e[["MAE", "RMSE", "MAE_high", "RMSE_high"]] for n, e in err.items()}, axis=1)
    per_site = per_site.swaplevel(axis=1).reindex(columns=["MAE", "RMSE", "MAE_high", "RMSE_high"], level=0)
    per_site.index = [SITE_SHORT[s] for s in per_site.index]
    per_site.insert(0, ("", "n days"), err["Persistence"].n.to_numpy())
    per_site.insert(1, ("", "n high"), err["Persistence"].n_high.to_numpy())
    hi = te.q_m3s > te.u95
    rows = []
    for n, c in MODELS.items():
        e, ae = err[n], (te[c] - te.q_m3s).abs()
        rows.append({"model": n, "nMAE (equal sites)": e.nMAE.mean(), "nRMSE (equal sites)": e.nRMSE.mean(),
                     "nMAE high (equal sites)": e.nMAE_high.mean(), "nRMSE high (equal sites)": e.nRMSE_high.mean(),
                     "nMAE (row-weighted)": (ae / te.q_med).mean(), "nMAE high (row-weighted)": (ae / te.u95)[hi].mean()})
    sk_models = [m for m in MODELS if m != "Persistence"]
    skill = pd.DataFrame({n: 1 - err[n][["MAE", "MAE_high"]].stack() / err["Persistence"][["MAE", "MAE_high"]].stack()
                          for n in sk_models}).reset_index()
    skill.columns = ["code_site", "metric"] + sk_models
    return per_site, pd.DataFrame(rows), skill
