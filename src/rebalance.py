"""Section 3.9: class rebalancing for the rare-event HGB classifier.

Variants (all fitted on training rows only; validation and test keep their natural prevalence):
    No rebalancing                      the reference (same as Section 3.2, inputs median-imputed for comparability)
    SMOTE 1:1                           synthetic positives until positives = negatives, within each site
    SMOTE, ratio tuned                  positives/negatives ratio chosen on validation PR-AUC
    Borderline-SMOTE, ratio tuned       synthesises only around positives whose neighbours are mostly negatives
    Random undersampling, ratio tuned   removes negatives instead of creating positives
    Balanced class weights              no resampling; positives weighted by n / (2 n₁)

Rebalancing changes the class prior the model learns, so its probabilities are too high for the real prevalence.
The prior-shift correction (Elkan, 2001) maps them back: odds' = odds × [π / (1 − π)] / [π_s / (1 − π_s)], with π the
real training prevalence and π_s the prevalence the model was trained at (per site for resampling, global for
class weights). The correction is monotone within a site, so it barely changes PR-AUC but restores calibration.
Hyperparameters are those of the main HGB classifier (Section 3.2)."""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, BorderlineSMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss

from .config import REBAL_VARIANTS, SITE_ORDER, SMOTE_K, SMOTE_RATIOS, THRESHOLDS
from .metrics import BlockResampler, alarm_metrics, best_f1_cutoff, episode_scores, episode_summary


def _classifier(params, class_weight=None):
    it, msl, leaves = params
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=it, min_samples_leaf=msl, max_leaf_nodes=leaves,
                                          l2_regularization=1.0, early_stopping=False, random_state=0,
                                          categorical_features="from_dtype", class_weight=class_weight)


def _sampler(kind, ratio):
    if kind == "smote":
        return SMOTE(sampling_strategy=ratio, k_neighbors=SMOTE_K, random_state=0)
    if kind == "borderline":
        return BorderlineSMOTE(sampling_strategy=ratio, k_neighbors=SMOTE_K, m_neighbors=10, kind="borderline-1", random_state=0)
    return RandomUnderSampler(sampling_strategy=ratio, random_state=0)


def _frame(Xn, site, num_cols):
    X = pd.DataFrame(Xn, columns=num_cols)
    X["site_cat"] = pd.Categorical(site, categories=SITE_ORDER)
    return X


def resample_by_site(Xn, y, site, kind, ratio):
    """Apply a sampler separately within each site, so that synthetic days never mix two rivers.
    Returns the resampled numeric matrix, labels and site codes. A site whose positives already reach the
    requested ratio, or where Borderline-SMOTE finds no positive near the boundary, is kept unchanged."""
    parts = []
    for s in SITE_ORDER:
        m = site == s
        Xs, ys = Xn[m], y[m]
        if ys.sum() / max((ys == 0).sum(), 1) < ratio:
            try:
                Xs, ys = _sampler(kind, ratio).fit_resample(Xs, ys)
            except (ValueError, RuntimeError):
                pass
        parts.append((Xs, ys, np.full(len(ys), s)))
    return (np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] for p in parts]))


def prior_correct(p, pi, pi_s):
    """Map probabilities learnt at prevalence pi_s back to prevalence pi (arrays broadcast per row)."""
    p = np.clip(p, 1e-9, 1 - 1e-9)
    odds = p / (1 - p) * (pi / (1 - pi)) / (pi_s / (1 - pi_s))
    return odds / (1 + odds)


def rebalancing_experiment(panel, tr, va, te, spec, best_params, B=1000, rng=None):
    """Fit every variant for Y95 and Y99 and score it on validation and test. P_dPR_AUC_pos is the share of
    month-block bootstrap resamples of the test period in which the variant's PR-AUC beats no rebalancing.
    Returns (results table, probabilities {(k, variant, corrected): test array}, chosen ratios)."""
    rng = rng or np.random.default_rng(0)
    rows, probs, ratios = [], {}, {}
    month = np.unique(te.date.dt.to_period("M").to_numpy(), return_inverse=True)[1]
    for k in THRESHOLDS:
        num_cols = spec.feats + [f"gap{k}"]
        imp = SimpleImputer(strategy="median").fit(tr[num_cols])
        Xtr, Xva, Xte = (imp.transform(f[num_cols]) for f in (tr, va, te))
        ytr, yva, yte = (f[f"y{k}"].astype(int).to_numpy() for f in (tr, va, te))
        str_, sva, ste = (f.code_site.to_numpy() for f in (tr, va, te))
        pi_site = pd.Series(ytr).groupby(str_).mean()                       # real training prevalence per site
        params = best_params[(k, "HGB classifier")]

        def fit_predict(kind=None, ratio=None, class_weight=None):
            if kind is None:
                X, y, s = Xtr, ytr, str_
            else:
                X, y, s = resample_by_site(Xtr, ytr, str_, kind, ratio)
            m = _classifier(params, class_weight).fit(_frame(X, s, num_cols), y)
            if class_weight == "balanced":
                pi_s_site = pd.Series(0.5, index=SITE_ORDER)
                pi_real = pd.Series(ytr.mean(), index=SITE_ORDER)
            else:
                pi_s_site = pd.Series(y).groupby(s).mean()
                pi_real = pi_site
            out = {}
            for sp, Xe, se in [("validation", Xva, sva), ("test", Xte, ste)]:
                p = m.predict_proba(_frame(Xe, se, num_cols))[:, 1]
                out[(sp, False)] = p
                out[(sp, True)] = prior_correct(p, pi_real.reindex(se).to_numpy(), pi_s_site.reindex(se).to_numpy())
            return out, len(y), float(y.mean())

        fits = {"No rebalancing": (fit_predict(), None),
                "SMOTE 1:1": (fit_predict("smote", 1.0), 1.0),
                "Balanced class weights": (fit_predict(class_weight="balanced"), None)}
        for name, kind in [("SMOTE, ratio tuned", "smote"), ("Borderline-SMOTE, ratio tuned", "borderline"),
                           ("Random undersampling, ratio tuned", "under")]:
            cand = {r: (fits["SMOTE 1:1"][0] if (kind == "smote" and r == 1.0) else fit_predict(kind, r)) for r in SMOTE_RATIOS}
            r_best = max(cand, key=lambda r: average_precision_score(yva, cand[r][0][("validation", False)]))
            fits[name] = (cand[r_best], r_best)
        ref_score = fits["No rebalancing"][0][0][("test", False)]
        rs = BlockResampler(month, yte)
        counts_all = [np.bincount(rng.integers(0, month.max() + 1, month.max() + 1), minlength=month.max() + 1) for _ in range(B)]
        counts_all = [c for c in counts_all if rs.positives(c) > 0]
        brier_clim = np.mean((ytr.mean() - yte) ** 2)
        for name in REBAL_VARIANTS:
            (out, n_train, prev_train), ratio = fits[name]
            ratios[(k, name)] = ratio
            d_pr = np.array([rs.ap(name, out[("test", False)], c) - rs.ap("ref", ref_score, c) for c in counts_all])
            for corrected in (False, True):
                if name == "No rebalancing" and corrected:
                    continue
                p_va, p_te = out[("validation", corrected)], out[("test", corrected)]
                probs[(k, name, corrected)] = p_te
                cut = best_f1_cutoff(yva, p_va)
                alarm = p_te >= cut
                ev, ae = episode_scores(panel, te, alarm, k)
                rows.append(dict(threshold=f"Y{k}", variant=name, probabilities="prior-corrected" if corrected else "raw",
                                 ratio=ratio, train_rows=n_train, train_prevalence=prev_train,
                                 val_PR_AUC=average_precision_score(yva, p_va), test_PR_AUC=average_precision_score(yte, p_te),
                                 dPR_AUC=average_precision_score(yte, p_te) - average_precision_score(yte, ref_score),
                                 P_dPR_AUC_pos=np.nan if name == "No rebalancing" else (d_pr > 0).mean(),
                                 test_BSS=1 - brier_score_loss(yte, p_te) / brier_clim, mean_prob=p_te.mean(),
                                 test_F1=alarm_metrics(yte, alarm)[2], **episode_summary(ev, ae)))
    return pd.DataFrame(rows), probs, ratios
