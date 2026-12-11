"""What the XGBoost regressor relies on: exact TreeSHAP values (Section 2.10).

XGBoost computes TreeSHAP natively (`pred_contribs=True`): each forecast of the change of log flow splits exactly into
a base value plus one signed contribution φ_j per predictor. φ = +0.1 ≈ +10 % on the forecast flow. The five one-hot
site columns are summed into one 'site' contribution."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from xgboost import DMatrix

from .config import SITE_DUM, TEXT2
from .models import tree_cols
from .plots import _finish

GROUP = {"lq": "flow", "month": "season", "lrain": "station rain", "lkrain": "kriged rain", "lup": "upstream", "site": "site"}


def group_of(f):
    return next(g for p, g in GROUP.items() if f.startswith(p))


def shap_values(model, frame, feats):
    """SHAP values (rows × predictors + 'site'), checked to add up to the model's raw predictions."""
    X = frame[tree_cols(feats)]
    contrib = model.get_booster().predict(DMatrix(X, missing=np.nan), pred_contribs=True)
    assert np.allclose(contrib.sum(1), model.predict(X), atol=1e-4), "SHAP values are not additive"
    phi = pd.DataFrame(contrib[:, :-1], columns=X.columns, index=frame.index)
    phi["site"] = phi[SITE_DUM].sum(1)
    return phi.drop(columns=SITE_DUM)


def shap_table(phi, frame, label):
    """Mean |φ| per predictor, its share of the total, and the direction (Spearman ρ between value and φ)."""
    tot, rows = phi.abs().mean().sum(), []
    for f in phi.columns:
        r = dict(features=label, predictor=f, group=group_of(f), mean_abs_shap=phi[f].abs().mean(), share=phi[f].abs().mean() / tot)
        if f != "site":
            ok = frame[f].notna()
            r["direction_rho"] = spearmanr(frame.loc[ok, f], phi.loc[ok, f]).statistic
        rows.append(r)
    return pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False)


def beeswarm(phis, frames, top=8, seed=0):
    """Figure 2.5: one dot per validation day, x = SHAP value, colour = predictor value (rank within the predictor)."""
    fig, axes = plt.subplots(1, len(phis), figsize=(6 * len(phis), 4.2), sharex=True)
    rng = np.random.default_rng(seed)
    for ax, (label, phi) in zip(np.atleast_1d(axes), phis.items()):
        order = phi.abs().mean().sort_values(ascending=False).index[:top][::-1]
        for i, f in enumerate(order):
            v = phi[f].to_numpy()
            x = frames[label][f].rank(pct=True).to_numpy() if f != "site" else np.full(len(v), np.nan)
            y = i + rng.uniform(-0.3, 0.3, len(v))
            ax.scatter(v[np.isnan(x)], y[np.isnan(x)], s=2, color="#cccccc", rasterized=True)
            sc = ax.scatter(v[~np.isnan(x)], y[~np.isnan(x)], s=2, c=x[~np.isnan(x)], cmap="coolwarm", vmin=0, vmax=1, rasterized=True)
        ax.set_yticks(range(len(order)), order); ax.axvline(0, color=TEXT2, lw=0.8)
        ax.set_xlabel("SHAP value (change of log flow; +0.1 ≈ +10 %)"); ax.set_title(f"{label} predictors", loc="left")
    cb = fig.colorbar(sc, ax=axes, shrink=0.6, pad=0.01); cb.set_label("predictor value (low → high)"); cb.set_ticks([])
    fig.suptitle("Figure 2.5 — What XGBoost relies on: SHAP values, validation days 2015–2019 (grey: site, no value scale)", x=0.02, ha="left")
    _finish(fig, "2.5")
