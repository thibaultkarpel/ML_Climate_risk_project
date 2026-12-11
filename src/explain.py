"""SHAP values of the HGB regressor (Section 2.8).

TreeSHAP (Lundberg et al. 2018, "tree_path_dependent") gives each prediction an exact additive decomposition:
prediction = base value + Σ_j φ_j, where φ_j is the Shapley value of predictor j (its average marginal contribution
over all orders in which the predictors can be revealed, with absent predictors integrated out along the tree paths
using the training-sample counts of each node). Unlike permutation importance it is signed, row by row, so it shows
the *direction* of each effect: plotting φ_j against the value of predictor j shows whether high values push the
forecast up or down.

Output scales: the HGB regressor predicts the change of log flow, Δ = log1p(Q(t)/median) − log1p(Q(t−1)/median), so
φ is in log units of change (φ = +0.1 ≈ +10 % on the forecast flow). The classifiers are explained on the log-odds
scale.

The `shap` package reads HGB trees through their numeric thresholds only, and would silently mis-route the
categorical splits on the site indicator. The trees are therefore converted here, with the categorical splits written
in shap's bitmask format (category c goes left when bit c − 1 is set), and the converted ensemble is checked to
reproduce the model's raw predictions exactly before any value is used."""
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from shap.explainers._tree import TreeEnsemble


def _ensemble(model):
    """shap TreeEnsemble equivalent to a fitted HGB regressor or binary classifier, and the column order it expects."""
    pre = model._preprocessor
    order = []
    if pre is not None:
        for _, _, idx in pre.transformers_:
            if isinstance(idx, slice):
                order += list(range(model.n_features_in_))[idx]
            else:
                idx = np.atleast_1d(idx)
                order += [int(k) for k in (np.flatnonzero(idx) if idx.dtype == bool else idx)]
    else:
        order = list(range(model.n_features_in_))
    trees, cats = [], []
    for it in model._predictors:
        pred = it[0]
        n = pred.nodes
        leaf = n["is_leaf"].astype(bool)
        L, R, F = (n[c].astype(np.int64) for c in ("left", "right", "feature_idx"))
        trees.append(dict(children_left=np.where(leaf, -1, L), children_right=np.where(leaf, -1, R),
                          children_default=np.where(leaf, -1, np.where(n["missing_go_to_left"], L, R)),
                          features=np.where(leaf, -2, F), thresholds=n["num_threshold"].astype(np.float64),
                          values=n["value"].astype(np.float64)[:, None], node_sample_weight=n["count"].astype(np.float64)))
        cat = []
        for j in np.flatnonzero(n["is_categorical"].astype(bool) & ~leaf):
            words = pred.raw_left_cat_bitsets[n["bitset_idx"][j]]
            left = [c for c in range(32 * len(words)) if (int(words[c // 32]) >> (c % 32)) & 1]
            cat.append((j, sum(2 ** c for c in left)))       # raw code c is passed as c + 1: bit c ↔ category c + 1
        cats.append(cat)
    base = float(np.ravel(model._baseline_prediction)[0])
    ens = TreeEnsemble(dict(trees=trees, base_offset=base, tree_output="raw_value", input_dtype=np.float64,
                            objective="squared_error"), model_output="raw")
    for i, cat in enumerate(cats):
        for j, mask in cat:
            ens.threshold_types[i, j], ens.thresholds[i, j] = 1, mask
    return ens, order


def _model_input(model, X):
    """Preprocessed design matrix (categorical columns first, as the trees expect), with category codes shifted by 1."""
    Z = np.asarray(model._preprocess_X(X, reset=False), dtype=np.float64).copy()
    n_cat = int(np.sum(model.is_categorical_)) if model.is_categorical_ is not None else 0
    Z[:, :n_cat] += 1
    return Z


def shap_values(model, X):
    """SHAP values (rows of X × predictors, in X's column order) and the base value, on the model's raw scale.
    Raises if the converted trees do not reproduce the model's raw predictions."""
    ens, order = _ensemble(model)
    Z = _model_input(model, X)
    raw = model._raw_predict(X).ravel()
    assert np.allclose(ens.predict(Z), raw, atol=1e-8), "converted trees do not reproduce the HGB predictions"
    phi = shap.TreeExplainer(ens).shap_values(Z)
    base = float(np.ravel(shap.TreeExplainer(ens).expected_value)[0])
    assert np.allclose(phi.sum(1) + base, raw, atol=1e-6), "SHAP values are not additive"
    names = list(X.columns)
    out = pd.DataFrame(phi, index=X.index, columns=[names[k] for k in order])[names]
    return out, base


def shap_table(phi, X, high=None, groups=None):
    """Per predictor: mean |SHAP| (all rows and, if `high` is a boolean mask, high-flow rows), its share of the total,
    and the direction: Spearman correlation between the predictor's value and its SHAP value (+1 = higher value,
    higher forecast). The site indicator has no direction."""
    rows = []
    tot = phi.abs().mean().sum()
    for f in phi.columns:
        r = dict(predictor=f, group=(groups or {}).get(f, ""), mean_abs_shap=phi[f].abs().mean(),
                 share=phi[f].abs().mean() / tot)
        if high is not None:
            r["mean_abs_shap_high"] = phi.loc[high, f].abs().mean()
        x = X[f]
        if isinstance(x.dtype, pd.CategoricalDtype):
            r["direction_rho"], r["direction"] = np.nan, "per site (Table)"
        else:
            ok = x.notna()
            rho = spearmanr(x[ok], phi.loc[ok, f]).statistic if ok.sum() > 10 and x[ok].nunique() > 1 else np.nan
            r["direction_rho"] = rho
            r["direction"] = ("higher → higher forecast" if rho >= 0.3 else "higher → lower forecast" if rho <= -0.3
                              else "non-monotonic / weak")
            r["missing_share"] = 1 - ok.mean()
        rows.append(r)
    t = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    t.insert(0, "rank", np.arange(1, len(t) + 1))
    return t


def site_shap(phi, X, labels):
    """Mean SHAP value of the site indicator for each site (the per-site offset the model has learnt)."""
    return (phi.site_cat.groupby(X.site_cat.astype(str).map(labels), observed=True).mean()
            .rename("mean SHAP of site indicator").to_frame().T)
