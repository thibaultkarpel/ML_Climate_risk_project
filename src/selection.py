"""Sections 2.11 (HGB regressor) and 3.9 (HGB classifier): greedy forward feature selection on validation.

Starting from the site indicator alone, each step adds the candidate predictor that most improves the validation
score of the selected model, until every candidate is in. The path shows the marginal value of each predictor
given those already chosen (unlike permutation importance, which removes one predictor from the full model).
Hyperparameters stay those selected in Section 2.4 (HGB regressor) and 3.2 (HGB classifier); nothing else is
re-tuned, and the test period is used only once, to score the subset that is best on validation."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .classify import hgb_classifier
from .config import FEATURE_GROUP, FWD_CANDIDATES
from .metrics import site_errors, to_flow
from .models import fit_hgb, predict_hgb


def _reg_scores(tr, ev, spec, feats):
    cols = feats + ["site_cat"]
    m = fit_hgb(tr, spec, cols)
    e = site_errors(ev, to_flow(predict_hgb(m, ev, spec, cols), ev))
    return e.nMAE.mean(), e.nMAE_high.mean()


def _greedy(score, candidates, higher_is_better, groups=None):
    """Generic forward selection: `score(feats)` returns (main, secondary). Returns the path as rows."""
    groups = groups or FEATURE_GROUP
    pick = (lambda d: max(d, key=lambda f: d[f][0])) if higher_is_better else (lambda d: min(d, key=lambda f: d[f][0]))
    chosen, remaining = [], list(candidates)
    main0, sec0 = score([])
    rows = [dict(step=0, added="(site indicator only)", group="Site", score=main0, secondary=sec0,
                 runner_up=None, runner_up_score=np.nan)]
    while remaining:
        trials = {f: score(chosen + [f]) for f in remaining}
        best = pick(trials)
        others = {f: v for f, v in trials.items() if f != best}
        second = pick(others) if others else None
        chosen.append(best)
        remaining.remove(best)
        rows.append(dict(step=len(chosen), added=best, group=groups.get(best, "Flow"), score=trials[best][0],
                         secondary=trials[best][1], runner_up=second,
                         runner_up_score=trials[second][0] if second else np.nan))
    path = pd.DataFrame(rows)
    path["delta"] = path.score.diff()
    return path


def forward_regression(tr, va, spec, candidates=FWD_CANDIDATES, groups=None):
    """Forward selection for the HGB regressor; criterion = validation nMAE (all days, equal site weights).
    Returns the path with nMAE, high-flow nMAE (/ u95) and skill against persistence on validation."""
    path = _greedy(lambda feats: _reg_scores(tr, va, spec, feats), candidates, higher_is_better=False, groups=groups)
    path = path.rename(columns={"score": "val_nMAE", "secondary": "val_nMAE_high", "runner_up_score": "runner_up_nMAE",
                                "delta": "delta_nMAE"})
    base = site_errors(va, va.q_lag1)
    path["val_skill"] = 1 - path.val_nMAE / base.nMAE.mean()
    path["val_skill_high"] = 1 - path.val_nMAE_high / base.nMAE_high.mean()
    return path


def forward_classifier(tr, va, spec, params, k=95, candidates=None, groups=None):
    """Forward selection for the HGB classifier of Y_k; criterion = validation PR-AUC (Brier score as secondary)."""
    candidates = (candidates or FWD_CANDIDATES) + [f"gap{k}"]
    ytr, yva = tr[f"y{k}"].astype(int), va[f"y{k}"].astype(int).to_numpy()

    def score(feats):
        cols = feats + ["site_cat"]
        p = hgb_classifier(*params).fit(tr[cols], ytr).predict_proba(va[cols])[:, 1]
        return average_precision_score(yva, p), np.mean((p - yva) ** 2)

    path = _greedy(score, candidates, higher_is_better=True, groups=groups)
    return path.rename(columns={"score": "val_PR_AUC", "secondary": "val_Brier", "runner_up_score": "runner_up_PR_AUC",
                                "delta": "delta_PR_AUC"})


def best_subset(path, col, higher_is_better, tol=0.0):
    """Smallest step whose score is within `tol` of the best score on the path, and its feature list."""
    best = path[col].max() if higher_is_better else path[col].min()
    ok = path[col] >= best - tol if higher_is_better else path[col] <= best + tol
    step = int(path.loc[ok, "step"].min())
    return step, path.loc[path.step.between(1, step), "added"].tolist()


def test_check_classifier(tr, te, spec, params, feats_fwd, k=95, extra_sets=None):
    """Test PR-AUC and Brier score of the HGB classifier with the forward-selected subset and with the selected set."""
    rows = []
    y = te[f"y{k}"].astype(int).to_numpy()
    sets = [("Selected set + gap (Section 3.2)", spec.feats + [f"gap{k}"])]
    sets += [(n, f + [f"gap{k}"]) for n, f in (extra_sets or {}).items()]
    sets += [(f"Forward subset ({len(feats_fwd)} predictors)", feats_fwd)]
    for name, feats in sets:
        cols = feats + ["site_cat"]
        p = hgb_classifier(*params).fit(tr[cols], tr[f"y{k}"].astype(int)).predict_proba(te[cols])[:, 1]
        rows.append(dict(feature_set=name, n_predictors=len(feats), test_PR_AUC=average_precision_score(y, p),
                         test_Brier=np.mean((p - y) ** 2)))
    return pd.DataFrame(rows)


def test_check(tr, te, spec, feats_fwd, extra_sets=None):
    """Test-period scores of the HGB regressor with the forward-selected subset and with the selected feature set."""
    rows = []
    base = site_errors(te, te.q_lag1)
    sets = [("Selected set (Section 2.5)", spec.feats)] + list((extra_sets or {}).items())
    sets += [(f"Forward subset ({len(feats_fwd)} predictors)", feats_fwd)]
    for name, feats in sets:
        nmae, high = _reg_scores(tr, te, spec, feats)
        rows.append(dict(feature_set=name, n_predictors=len(feats), test_nMAE=nmae, test_nMAE_high=high,
                         test_skill=1 - nmae / base.nMAE.mean(), test_skill_high=1 - high / base.nMAE_high.mean()))
    return pd.DataFrame(rows)
