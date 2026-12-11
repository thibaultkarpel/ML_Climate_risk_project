"""Section 2.12: target scale — log(1 + Q/median) vs Q/median, with squared, absolute-error and Poisson losses.

The main models fit y = log(1 + Q/median): a squared error in log space weights relative errors, and the
back-transformed forecast is close to a conditional median. The alternatives fit r = Q/median directly (dividing by
the site's training median is still needed, or the Seine at Paris would dominate the loss):
    squared error    predicts the conditional mean of r; floods weigh much more than in log space
    absolute error   predicts the conditional median of r, i.e. it optimises the MAE that is reported
    Poisson          log link inside the model (multiplicative structure, positive forecasts), loss on the r scale
"level" fits the target itself, "change" fits its difference with yesterday (log ratio, or (Q(t) − Q(t−1))/median),
and adds yesterday's value back. Every HGB variant gets the same small grid on validation; the random forest keeps
the settings selected in Section 2.4 (absolute-error forests are too slow to fit here)."""
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from .config import RF_TREES
from .metrics import site_errors, to_flow
from .models import staged_at


@dataclass(frozen=True)
class Target:
    scale: str      # "log" or "ratio"
    form: str       # "level" or "change"
    loss: str       # "squared_error", "absolute_error" or "poisson"

    def fit_target(self, f):
        if self.scale == "log":
            y, off = f.y, f.lq_lag1
        else:
            y, off = f.q_m3s / f.q_med, f.q_lag1 / f.q_med
        return y - off if self.form == "change" else y

    def to_flow(self, pred, f):
        if self.scale == "log":
            return to_flow(pred + (f.lq_lag1.to_numpy() if self.form == "change" else 0), f)
        off = (f.q_lag1 / f.q_med).to_numpy() if self.form == "change" else 0
        return np.clip(f.q_med.to_numpy() * (pred + off), 0, None)


HGB_TARGETS = {
    "log(1+Q/med), level · squared": Target("log", "level", "squared_error"),
    "log(1+Q/med), change · squared (main)": Target("log", "change", "squared_error"),
    "Q/med, level · squared": Target("ratio", "level", "squared_error"),
    "Q/med, change · squared": Target("ratio", "change", "squared_error"),
    "Q/med, level · absolute": Target("ratio", "level", "absolute_error"),
    "Q/med, change · absolute": Target("ratio", "change", "absolute_error"),
    "Q/med, level · Poisson": Target("ratio", "level", "poisson"),
}
RF_TARGETS = {
    "log(1+Q/med), change · squared (main)": (Target("log", "change", "squared_error"), "squared_error"),
    "Q/med, level · squared": (Target("ratio", "level", "squared_error"), "squared_error"),
    "Q/med, change · squared": (Target("ratio", "change", "squared_error"), "squared_error"),
    "Q/med, level · Poisson": (Target("ratio", "level", "poisson"), "poisson"),
}
GRID = dict(learning_rate=[0.05, 0.1], max_leaf_nodes=[15, 31], min_samples_leaf=[20, 100])
ITERS = [200, 500]


def _scores(f, q_hat):
    e = site_errors(f, q_hat)
    return e.nMAE.mean(), e.nMAE_high.mean(), e.nbias_high.mean()


def target_comparison(tr, va, te, spec):
    """Table 2.13: every target variant, tuned on validation nMAE (HGB) or with the selected settings (random forest),
    scored on validation and test. best_val_all_days / best_val_high_flow mark, per model, the variant with the
    lowest validation nMAE on all days / on high-flow days."""
    cols_h, cols_f = spec.hgb_cols, spec.rf_cols
    base = {sp: site_errors(f, f.q_lag1) for sp, f in [("validation", va), ("test", te)]}
    rows = []
    for name, t in HGB_TARGETS.items():
        best = None
        for lr, leaves, msl in product(*GRID.values()):
            m = HistGradientBoostingRegressor(loss=t.loss, learning_rate=lr, max_iter=ITERS[-1], max_leaf_nodes=leaves,
                                              min_samples_leaf=msl, l2_regularization=1.0, early_stopping=False,
                                              random_state=0, categorical_features="from_dtype")
            m.fit(tr[cols_h], t.fit_target(tr))
            for it, pv in staged_at(m, va[cols_h], ITERS).items():
                s = _scores(va, t.to_flow(pv, va))
                if best is None or s[0] < best[0][0]:
                    best = (s, (lr, it, leaves, msl), m)
        (v_all, v_high, v_bias), (lr, it, leaves, msl), m = best
        pt = staged_at(m, te[cols_h], [it])[it]
        t_all, t_high, t_bias = _scores(te, t.to_flow(pt, te))
        rows.append(dict(model="HGB", target=name, scale=t.scale, form=t.form, loss=t.loss,
                         settings=f"lr={lr:g}, iter={it}, leaves={leaves}, min_leaf={msl}",
                         val_nMAE=v_all, val_nMAE_high=v_high, val_nbias_high=v_bias,
                         test_nMAE=t_all, test_nMAE_high=t_high, test_nbias_high=t_bias))
    for name, (t, crit) in RF_TARGETS.items():
        m = RandomForestRegressor(**RF_TREES, **spec.rf_params, criterion=crit, n_jobs=-1, random_state=0)
        m.fit(tr[cols_f], t.fit_target(tr))
        v_all, v_high, v_bias = _scores(va, t.to_flow(m.predict(va[cols_f]), va))
        t_all, t_high, t_bias = _scores(te, t.to_flow(m.predict(te[cols_f]), te))
        rows.append(dict(model="Random forest", target=name, scale=t.scale, form=t.form, loss=t.loss,
                         settings=f"max_features={spec.rf_params['max_features']:g}, min_leaf={spec.rf_params['min_samples_leaf']}",
                         val_nMAE=v_all, val_nMAE_high=v_high, val_nbias_high=v_bias,
                         test_nMAE=t_all, test_nMAE_high=t_high, test_nbias_high=t_bias))
    tab = pd.DataFrame(rows)
    for sp in ("val", "test"):
        b = base["validation" if sp == "val" else "test"]
        tab[f"{sp}_skill"] = 1 - tab[f"{sp}_nMAE"] / b.nMAE.mean()
        tab[f"{sp}_skill_high"] = 1 - tab[f"{sp}_nMAE_high"] / b.nMAE_high.mean()
    tab["best_val_all_days"] = tab.groupby("model").val_nMAE.transform("min").eq(tab.val_nMAE)
    tab["best_val_high_flow"] = tab.groupby("model").val_nMAE_high.transform("min").eq(tab.val_nMAE_high)
    return tab
