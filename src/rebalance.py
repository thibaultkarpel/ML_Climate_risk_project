"""Section 3.6: does rebalancing the training set help the XGBoost classifier? (base predictors)

Variants, all applied to training rows only and within each site (synthetic days never mix two rivers); validation
and test keep their natural prevalence:
    No rebalancing                      the reference
    SMOTE 1:1                           synthetic positives, interpolated between a positive day and one of its
                                        5 nearest positive neighbours, until positives = negatives
    SMOTE, ratio tuned                  positives / negatives ratio chosen on validation PR-AUC
    Random undersampling, ratio tuned   negatives removed instead of positives created
    Balanced class weights              no resampling; positives weighted by n / (2 n₁)

A model trained at an artificial prevalence π_s over-estimates probabilities at the real prevalence π. The prior-shift
correction (Elkan, 2001) maps them back: odds' = odds × [π / (1 − π)] / [π_s / (1 − π_s)]. It is monotone within a
site, so it leaves the ranking (PR-AUC) almost unchanged and only restores calibration.
"""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .classify import alarm_calendar
from .config import DECLUSTER_DAYS, EARLY_DAYS, REBAL_VARIANTS, SITE_ORDER, SMOTE_K, SMOTE_RATIOS, THRESHOLDS, XGB_FIXED
from .metrics import alarm_metrics, best_f1_cutoff, episode_eval


def _sampler(kind, ratio):
    if kind == "smote":
        return SMOTE(sampling_strategy=ratio, k_neighbors=SMOTE_K, random_state=0)
    return RandomUnderSampler(sampling_strategy=ratio, random_state=0)


def resample_by_site(X, y, site, kind, ratio, scaler=None):
    """Apply a sampler separately within each site. A site whose positives already reach the ratio is unchanged.
    For SMOTE, Euclidean k-NN distances are computed in standardised space (`scaler` fitted on training rows)."""
    parts = []
    for s in SITE_ORDER:
        m = site == s
        Xs, ys = X[m], y[m]
        if ys.sum() / max((ys == 0).sum(), 1) < ratio:
            if kind == "smote" and scaler is not None:
                Xs_s, ys = _sampler(kind, ratio).fit_resample(scaler.transform(Xs), ys)
                Xs = scaler.inverse_transform(Xs_s)
            else:
                Xs, ys = _sampler(kind, ratio).fit_resample(Xs, ys)
        parts.append((Xs, ys, np.full(len(ys), s)))
    return np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts])


def prior_correct(p, pi, pi_s):
    """Map probabilities learnt at prevalence pi_s back to prevalence pi (arrays broadcast per row)."""
    p = np.clip(p, 1e-9, 1 - 1e-9)
    odds = p / (1 - p) * (pi / (1 - pi)) / (pi_s / (1 - pi_s))
    return odds / (1 + odds)


def _design(X, site):
    return np.c_[X, (site[:, None] == np.array(SITE_ORDER)[None, :]).astype(float)]


def rebalancing_experiment(panel, tr, va, te, feats, xgb_params):
    """`xgb_params`: {threshold: XGBoost settings}. Fit every variant for Y95 and Y99 (XGBoost with the hyperparameters selected without rebalancing; inputs
    median-imputed, as SMOTE cannot interpolate missing values) and score it on the test period."""
    rows = []
    for k in THRESHOLDS:
        cols = feats + [f"gap{k}"]
        imp = SimpleImputer(strategy="median").fit(tr[cols])
        (Xtr, Xva, Xte), (ytr, yva, yte), (s_tr, s_va, s_te) = [[g(f) for f in (tr, va, te)] for g in
            (lambda f: imp.transform(f[cols]), lambda f: f[f"y{k}"].astype(int).to_numpy(), lambda f: f.code_site.to_numpy())]
        scaler = StandardScaler().fit(Xtr)
        pi_site = pd.Series(ytr).groupby(s_tr).mean()

        def fit_predict(kind=None, ratio=None, balanced=False):
            X, y, s = (Xtr, ytr, s_tr) if kind is None else resample_by_site(Xtr, ytr, s_tr, kind, ratio, scaler=scaler)
            w = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum()))) if balanced else None
            m = XGBClassifier(**XGB_FIXED, **xgb_params[k]).fit(_design(X, s), y, sample_weight=w)
            pi_s = pd.Series(0.5, index=SITE_ORDER) if balanced else pd.Series(y).groupby(s).mean()   # weighted prevalence
            out = {}
            for sp, Xe, se in [("validation", Xva, s_va), ("test", Xte, s_te)]:
                p = m.predict_proba(_design(Xe, se))[:, 1]
                out[(sp, False)] = p
                pi = pd.Series(ytr.mean(), index=SITE_ORDER) if balanced else pi_site
                out[(sp, True)] = prior_correct(p, pi.reindex(se).to_numpy(), pi_s.reindex(se).to_numpy())
            return out, float(y.mean())

        fits = {"No rebalancing": (fit_predict(), None), "SMOTE 1:1": (fit_predict("smote", 1.0), 1.0),
                "Balanced class weights": (fit_predict(balanced=True), None)}
        for name, kind in [("SMOTE, ratio tuned", "smote"), ("Random undersampling, ratio tuned", "under")]:
            cand = {r: fit_predict(kind, r) for r in SMOTE_RATIOS}
            r_best = max(cand, key=lambda r: average_precision_score(yva, cand[r][0][("validation", False)]))
            fits[name] = (cand[r_best], r_best)
        ref = average_precision_score(yte, fits["No rebalancing"][0][0][("test", False)])
        brier_ref = np.mean((ytr.mean() - yte) ** 2)
        for name in REBAL_VARIANTS:
            (out, prev), ratio = fits[name]
            for corrected in (False, True):
                if name == "No rebalancing" and corrected:
                    continue
                p_va, p_te = out[("validation", corrected)], out[("test", corrected)]
                alarm = p_te >= best_f1_cutoff(yva, p_va)
                ev, ae = episode_eval(alarm_calendar(panel, te, alarm), f"y{k}", "alarm", early=EARLY_DAYS, min_gap=DECLUSTER_DAYS)
                rows.append(dict(threshold=f"Y{k}", variant=name, probabilities="prior-corrected" if corrected else "raw",
                                 ratio=ratio, train_prevalence=prev, test_PR_AUC=average_precision_score(yte, p_te),
                                 dPR_AUC=average_precision_score(yte, p_te) - ref, test_BSS=1 - brier_score_loss(yte, p_te) / brier_ref,
                                 mean_prob=p_te.mean(), test_F1=alarm_metrics(yte, alarm)[2], recall=ev.detected.mean(),
                                 anticipated=(ev.detected & (ev.lead >= 0)).mean(), false_alarm_episodes=int((ae.status == "false alarm").sum())))
    return pd.DataFrame(rows)
