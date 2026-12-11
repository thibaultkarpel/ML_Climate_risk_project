"""Do lower-quality discharge values help as extra TRAINING data? (Section 3.7)

The supplied rule keeps validated and good values only; the validated values qualified 'doubtful' or 'not qualified'
are mostly flood days (Section 0.3). They are added to the 1995–2014 training rows only: validation and test keep
the clean record and the same rows, so the question is whether the extra flood days help to forecast clean
observations. Median, thresholds and hyperparameters are the baseline ones (base predictors, XGBoost)."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .classify import make_classifier
from .config import THRESHOLDS
from .metrics import BlockResampler, site_errors, to_flow
from .models import change, make_model, predict_log, tree_cols

RECORDS = ["Clean (validated, good)", "Clean + lower-quality (validated, any qualification)"]


def lower_quality_record(q):
    """Validated values of any qualification (the reported value where the status is 'validated')."""
    rep = q.q_reported_m3s
    return q.assign(q_m3s=rep.where(rep.ge(0) & q.code_statut.eq(16)))


def experiment(q, make_panel, panel, feats, reg_params, cls_params, B=1000, seed=0):
    """Fit XGBoost (regressor and Y95/Y99 classifiers) on the training rows of each record; score on the baseline
    validation and test rows. Returns the score table and a paired year-block bootstrap of the test differences."""
    pans = {RECORDS[0]: panel, RECORDS[1]: make_panel(q_in=lower_quality_record(q))}
    X = tree_cols(feats)
    rows, test_scores = [], {}
    for rec, p_ in pans.items():
        t = p_.loc[p_.evaluable & p_.split.eq("train")]
        reg = make_model("XGBoost", feats, reg_params).fit(t[X], change(t))
        cls = {k: make_classifier("XGBoost", feats + [f"gap{k}"], cls_params[k]).fit(t[tree_cols(feats + [f"gap{k}"])], t[f"y{k}"].astype(int))
               for k in THRESHOLDS}
        row = dict(train=rec, train_rows=len(t), **{f"train_days_Y{k}": int(t[f"y{k}"].sum()) for k in THRESHOLDS})
        for split in ("validation", "test"):
            f = panel.loc[panel.evaluable & panel.split.eq(split)]
            e, e_p = site_errors(f, to_flow(predict_log("XGBoost", reg, f, feats), f)), site_errors(f, f.q_lag1)
            row[f"{split}_skill_high"] = 1 - e.nMAE_high.mean() / e_p.nMAE_high.mean()
            for k in THRESHOLDS:
                pr = cls[k].predict_proba(f[tree_cols(feats + [f"gap{k}"])])[:, 1]
                row[f"{split}_PR_AUC_Y{k}"] = average_precision_score(f[f"y{k}"].astype(int), pr)
                if split == "test":
                    test_scores[(rec, k)] = pr
        rows.append(row)
    te = panel.loc[panel.evaluable & panel.split.eq("test")]
    year = te.date.dt.year.to_numpy() - 2020
    rng, boot = np.random.default_rng(seed), []
    for k in THRESHOLDS:
        rs = BlockResampler(year, te[f"y{k}"].astype(int).to_numpy())
        counts = [c for c in (np.bincount(rng.integers(0, 5, 5), minlength=5) for _ in range(B)) if rs.positives(c) > 0]
        d = np.array([rs.ap("lq", test_scores[(RECORDS[1], k)], c) - rs.ap("clean", test_scores[(RECORDS[0], k)], c) for c in counts])
        boot.append(dict(threshold=f"Y{k}", dPR_AUC=rows[1][f"test_PR_AUC_Y{k}"] - rows[0][f"test_PR_AUC_Y{k}"],
                         dPR_AUC_lo=np.percentile(d, 5), dPR_AUC_hi=np.percentile(d, 95), P_better=(d > 0).mean()))
    return pd.DataFrame(rows), pd.DataFrame(boot)
