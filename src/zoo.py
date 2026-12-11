"""Sections 2.13 and 3.12: other regression and classification methods (from the course), compared with the main models.

Same rows, predictors and protocol as Parts 1 and 2: each method has a small grid, the configuration with the best
validation score is kept (nMAE for the regressors, PR-AUC for the classifiers), and the test period is scored once.
Regressors also choose their target on validation: log level y, or log change y − log1p(Q(t−1)/median), as in
Section 2.4. Linear, neighbour and kernel models see the predictors after median imputation (with missing
indicators) and standardisation, plus one-hot site columns; the tree models see the raw predictors and the site as a
categorical variable.

Methods
- Elastic net: least squares with an L1 + L2 penalty α (l1_ratio · |β|₁ + (1 − l1_ratio)/2 · |β|²₂); l1_ratio = 1 is the
  Lasso, which sets some coefficients exactly to zero. For classes: elastic-net logistic regression.
- k-nearest neighbours ("analogues"): the forecast is the mean target of the k most similar training days
  (Euclidean distance on the standardised predictors). `site_weight` multiplies the one-hot site columns: 10 makes
  the neighbours come from the same site.
- Kernel ridge regression (RBF): ridge regression in the feature space of the Gaussian kernel exp(−γ‖x − x'‖²). The
  exact method needs the n × n kernel matrix (34k² ≈ 9 GB), so the kernel is approximated with a Nyström map on 1,500
  training days, then a ridge regression is fitted on it. For classes: kernel logistic regression on the same map.
- XGBoost: gradient-boosted trees (second-order boosting with L2-penalised leaf weights, histogram splits, native
  missing values and categorical site); the numbers of trees are read from one fit with `iteration_range`."""
import time
import warnings
from itertools import product

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, f1_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from .config import CLS_MODELS, THRESHOLDS
from .metrics import BlockResampler, best_f1_cutoff, episode_scores, episode_summary, site_errors, to_flow

N_KERNEL = 1500            # Nyström landmarks
N_BOOT = 1000              # year-block bootstrap resamples
FAMILY = {"Persistence": "Baseline", "Ridge": "Linear", "Logistic": "Linear", "Elastic net": "Linear",
          "Elastic-net logistic": "Linear", "k-nearest neighbours": "Neighbours", "Kernel ridge (RBF)": "Kernel",
          "Kernel logistic (RBF)": "Kernel",
          "Random forest": "Trees", "HGB": "Trees", "HGB classifier": "Trees", "XGBoost": "Trees"}
REG_NEW = ["Elastic net", "k-nearest neighbours", "Kernel ridge (RBF)", "XGBoost"]
CLS_NEW = ["Elastic-net logistic", "k-nearest neighbours", "Kernel logistic (RBF)", "XGBoost"]
XGB_TREES = [200, 500]


def _scale(X, w):
    return X * w


def design(features, site_weight=1.0):
    """Median imputation with missing indicators and standardisation of `features`; one-hot site × `site_weight`."""
    site = make_pipeline(OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                         FunctionTransformer(_scale, kw_args={"w": site_weight}))
    return ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), features),
                              ("site", site, ["code_site"])])


def _grid(**kw):
    keys = list(kw)
    return [dict(zip(keys, v)) for v in product(*kw.values())]


def _kernel(feats, gamma):
    return [design(feats), Nystroem(gamma=gamma, n_components=N_KERNEL, random_state=0)]


REG_GRIDS = {
    "Elastic net": (_grid(alpha=[1e-4, 1e-3, 1e-2, 1e-1], l1_ratio=[0.2, 0.5, 1.0]),
                    lambda f, alpha, l1_ratio: make_pipeline(design(f), ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=10000))),
    "k-nearest neighbours": (_grid(n_neighbors=[10, 25, 50, 100], weights=["uniform", "distance"], site_weight=[1.0, 10.0]),
                             lambda f, n_neighbors, weights, site_weight: make_pipeline(
                                 design(f, site_weight), KNeighborsRegressor(n_neighbors=n_neighbors, weights=weights))),
    "Kernel ridge (RBF)": (_grid(gamma=[0.01, 0.02, 0.05, 0.1], alpha=[0.01, 0.1, 1.0, 10.0]),
                           lambda f, gamma, alpha: make_pipeline(*_kernel(f, gamma), Ridge(alpha=alpha))),
}
XGB_GRID = _grid(max_depth=[3, 6], learning_rate=[0.05, 0.1], min_child_weight=[5, 20, 50])

CLS_GRIDS = {
    "Elastic-net logistic": (_grid(C=[0.01, 0.1, 1.0, 10.0], l1_ratio=[0.2, 0.5, 1.0]),
                             lambda f, C, l1_ratio: make_pipeline(design(f), LogisticRegression(
                                 C=C, l1_ratio=l1_ratio, solver="saga", max_iter=5000))),
    "k-nearest neighbours": (_grid(n_neighbors=[25, 50, 100, 200, 400], site_weight=[1.0, 10.0]),
                             lambda f, n_neighbors, site_weight: make_pipeline(
                                 design(f, site_weight), KNeighborsClassifier(n_neighbors=n_neighbors))),
    "Kernel logistic (RBF)": (_grid(gamma=[0.02, 0.05, 0.1, 0.2], C=[1.0, 10.0, 100.0]),
                              lambda f, gamma, C: make_pipeline(*_kernel(f, gamma), LogisticRegression(C=C, max_iter=5000))),
}


def _fit(model, X, y):
    """Fit, recording whether the solver reported non-convergence (the warning itself is silenced)."""
    t0 = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    return model, time.time() - t0, not any(issubclass(x.category, ConvergenceWarning) for x in w)


def _fmt(params):
    return ", ".join(f"{k}={v}" for k, v in params.items())


def _xgb(cls, **kw):
    return cls(n_estimators=max(XGB_TREES), tree_method="hist", enable_categorical=True, subsample=1.0, reg_lambda=1.0,
               random_state=0, n_jobs=-1, **kw)


# ------------------------------------------------------------------ Part 1: regressors
def _pooled(f, flow):
    e = site_errors(f, flow)
    return e.nMAE.mean(), e.nMAE_high.mean()


def regression_zoo(tr, va, te, spec, reference):
    """Section 2.13. `reference` = {"validation": {model: flow}, "test": {model: flow}} for the main models.
    Returns the grid (every configuration, validation), the comparison table and the test forecasts of all models."""
    feats = spec.feats
    rows, best = [], {}
    targets = {"level": (tr.y, 0, 0), "change": (tr.y - tr.lq_lag1, va.lq_lag1.to_numpy(), te.lq_lag1.to_numpy())}
    for name, (grid, build) in REG_GRIDS.items():
        for params in grid:
            for tgt, (y_tr, off_va, off_te) in targets.items():
                m, fit_s, conv = _fit(build(feats, **params), tr, y_tr)
                p_va = to_flow(m.predict(va) + off_va, va)
                n_all, n_high = _pooled(va, p_va)
                rows.append(dict(model=name, target=tgt, params=_fmt(params), val_nMAE=n_all, val_nMAE_high=n_high, fit_s=fit_s,
                                 converged=conv))
                if name not in best or n_all < best[name][0]:
                    desc = f"target={tgt}, {_fmt(params)}"
                    if name == "Elastic net":
                        coef = m[-1].coef_
                        desc += f" ({int((coef != 0).sum())} of {coef.size} coefficients non-zero)"
                    best[name] = (n_all, desc, lambda f, m=m, tgt=tgt: to_flow(
                        m.predict(f) + (f.lq_lag1.to_numpy() if tgt == "change" else 0), f))
    cols = feats + ["site_cat"]
    for params in XGB_GRID:
        for tgt, (y_tr, off_va, off_te) in targets.items():
            m, fit_s, _ = _fit(_xgb(XGBRegressor, **params), tr[cols], y_tr)
            for n_trees in XGB_TREES:
                p_va = to_flow(m.predict(va[cols], iteration_range=(0, n_trees)) + off_va, va)
                n_all, n_high = _pooled(va, p_va)
                p_ = {**params, "n_estimators": n_trees}
                rows.append(dict(model="XGBoost", target=tgt, params=_fmt(p_), val_nMAE=n_all, val_nMAE_high=n_high, fit_s=fit_s,
                                 converged=True))
                if "XGBoost" not in best or n_all < best["XGBoost"][0]:
                    best["XGBoost"] = (n_all, f"target={tgt}, {_fmt(p_)}", lambda f, m=m, tgt=tgt, n=n_trees: to_flow(
                        m.predict(f[cols], iteration_range=(0, n)) + (f.lq_lag1.to_numpy() if tgt == "change" else 0), f))
    grid = pd.DataFrame(rows)
    preds = {sp: dict(reference[sp]) for sp in ("validation", "test")}
    for name in REG_NEW:
        preds["validation"][name] = best[name][2](va)
        preds["test"][name] = best[name][2](te)
    boot = _year_boot_regression(te, preds["test"], ref="HGB")
    out = []
    for name in list(reference["test"]) + REG_NEW:
        v_all, v_high = _pooled(va, preds["validation"][name])
        t_all, t_high = _pooled(te, preds["test"][name])
        out.append(dict(model=name, family=FAMILY[name], selected=best[name][1] if name in best else "Sections 2.4–2.5",
                        val_nMAE=v_all, val_nMAE_high=v_high, test_nMAE=t_all, test_nMAE_high=t_high, **boot.get(name, {})))
    tab = pd.DataFrame(out)
    p0 = tab.set_index("model").loc["Persistence"]
    tab["test_skill"] = 1 - tab.test_nMAE / p0.test_nMAE
    tab["test_skill_high"] = 1 - tab.test_nMAE_high / p0.test_nMAE_high
    tab["fit_s"] = tab.model.map(grid.groupby("model").fit_s.median())
    return grid, tab, preds


def _year_boot_regression(te, preds, ref="HGB", n_boot=N_BOOT, seed=0):
    """Paired year-block bootstrap of the pooled test nMAE (equal site weights): 90 % interval of the difference with
    `ref` (negative = better than `ref`) and share of resamples in which the model is better, all days and high days."""
    rng = np.random.default_rng(seed)
    years = te.date.dt.year.to_numpy()
    uy, yi = np.unique(years, return_inverse=True)
    sites, si = np.unique(te.code_site.to_numpy(), return_inverse=True)
    q, med, u95 = te.q_m3s.to_numpy(), te.q_med.to_numpy(), te.u95.to_numpy()
    high = q > u95
    C = rng.multinomial(len(uy), np.full(len(uy), 1 / len(uy)), size=n_boot).astype(float)    # (B, years)

    def agg(v, mask):
        M = np.zeros((len(sites), len(uy)))
        np.add.at(M, (si[mask], yi[mask]), v[mask])
        return M

    N_all, N_high = agg(np.ones_like(q), np.ones_like(high)), agg(np.ones_like(q), high)

    def pooled_boot(flow):
        a = np.abs(np.asarray(flow) - q)
        A, H = agg(a / med, np.ones_like(high)), agg(a / u95, high)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.nanmean((C @ A.T) / (C @ N_all.T), axis=1), np.nanmean((C @ H.T) / (C @ N_high.T), axis=1)

    r_all, r_high = pooled_boot(preds[ref])
    out = {}
    for name, flow in preds.items():
        if name == ref:
            continue
        b_all, b_high = pooled_boot(flow)
        d_all, d_high = b_all - r_all, b_high - r_high
        out[name] = dict(d_nMAE_vs_HGB_lo=np.quantile(d_all, 0.05), d_nMAE_vs_HGB_hi=np.quantile(d_all, 0.95),
                         P_better_than_HGB=float((d_all < 0).mean()),
                         d_nMAE_high_vs_HGB_lo=np.quantile(d_high, 0.05), d_nMAE_high_vs_HGB_hi=np.quantile(d_high, 0.95),
                         P_better_than_HGB_high=float((d_high < 0).mean()))
    return out


# ------------------------------------------------------------------ Part 2: classifiers
def classification_zoo(tr, va, te, panel, spec, cls):
    """Section 3.12. `cls` = the result of classify.select_classifiers (main classifiers, same rows). Returns the grid
    and, per threshold, daily scores, episode scores and a paired year-block bootstrap of PR-AUC vs the HGB classifier."""
    rows, out = [], []
    years = te.date.dt.year.to_numpy()
    uy, yi = np.unique(years, return_inverse=True)
    rng = np.random.default_rng(0)
    C = rng.multinomial(len(uy), np.full(len(uy), 1 / len(uy)), size=N_BOOT)
    for k in THRESHOLDS:
        feats = spec.feats + [f"gap{k}"]
        ytr, yva, yte = (f[f"y{k}"].astype(int).to_numpy() for f in (tr, va, te))
        best = {}
        for name, (grid, build) in CLS_GRIDS.items():
            for params in grid:
                m, fit_s, conv = _fit(build(feats, **params), tr, ytr)
                pr = average_precision_score(yva, m.predict_proba(va)[:, 1])
                rows.append(dict(threshold=f"Y{k}", model=name, params=_fmt(params), val_PR_AUC=pr, fit_s=fit_s, converged=conv))
                if name not in best or pr > best[name][0]:
                    best[name] = (pr, _fmt(params), lambda f, m=m: m.predict_proba(f)[:, 1])
        cols = feats + ["site_cat"]
        for params in XGB_GRID:
            m, fit_s, _ = _fit(_xgb(XGBClassifier, objective="binary:logistic", **params), tr[cols], ytr)
            for n_trees in XGB_TREES:
                pr = average_precision_score(yva, m.predict_proba(va[cols], iteration_range=(0, n_trees))[:, 1])
                p_ = {**params, "n_estimators": n_trees}
                rows.append(dict(threshold=f"Y{k}", model="XGBoost", params=_fmt(p_), val_PR_AUC=pr, fit_s=fit_s, converged=True))
                if "XGBoost" not in best or pr > best["XGBoost"][0]:
                    best["XGBoost"] = (pr, _fmt(p_), lambda f, m=m, n=n_trees: m.predict_proba(f[cols], iteration_range=(0, n))[:, 1])
        # scores (ranking), probabilities and alarms for every model on validation and test
        S = {}
        for name in CLS_MODELS:
            S[name] = dict(score_va=cls.scores[(k, name, "validation")], score_te=cls.scores[(k, name, "test")],
                           prob_te=cls.probs[(k, name, "test")], alarm_te=cls.alarms[(k, name, "test")], selected="Section 3.2")
        for name in CLS_NEW:
            p_va, p_te = best[name][2](va), best[name][2](te)
            S[name] = dict(score_va=p_va, score_te=p_te, prob_te=p_te, alarm_te=p_te >= best_f1_cutoff(yva, p_va), selected=best[name][1])
        rs = BlockResampler(yi, yte)
        ref = np.array([rs.ap(("ref", k), np.asarray(S["HGB classifier"]["score_te"], float), c) for c in C])
        clim = np.mean((ytr.mean() - yte) ** 2)
        for name, s in S.items():
            ev = episode_summary(*episode_scores(panel, te, s["alarm_te"], k))
            r = dict(threshold=f"Y{k}", model=name, family=FAMILY[name], selected=s["selected"],
                     val_PR_AUC=average_precision_score(yva, s["score_va"]), test_PR_AUC=average_precision_score(yte, s["score_te"]),
                     test_BSS=1 - np.mean((np.asarray(s["prob_te"], float) - yte) ** 2) / clim,
                     test_F1=f1_score(yte, np.asarray(s["alarm_te"], bool)), event_recall=ev["event_recall"],
                     by_onset=ev["by_onset"], false_alarms=ev["false_alarms"])
            if name != "HGB classifier":
                b = np.array([rs.ap((name, k), np.asarray(s["score_te"], float), c) for c in C]) - ref
                r.update(d_PR_AUC_vs_HGB_lo=np.quantile(b, 0.05), d_PR_AUC_vs_HGB_hi=np.quantile(b, 0.95), P_better_than_HGB=float((b > 0).mean()))
            out.append(r)
    grid = pd.DataFrame(rows)
    tab = pd.DataFrame(out)
    tab["fit_s"] = [grid.loc[(grid.threshold == t) & (grid.model == m)].fit_s.median() if m in CLS_NEW else np.nan
                    for t, m in zip(tab.threshold, tab.model)]
    return grid, tab
