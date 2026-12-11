"""Section 3.11: do lower-quality discharge values help when they are added to the training set only?

Records (src.data.quality_records): Baseline = validated and good; A = validated, any qualification (adds the
"doubtful" and "not qualified" values, most of them rejected flood days). Record B (all reported values, including
the provisional ones) adds nothing in training, because every 1995–2014 value is validated (checked below).

Each model panel is built from one record with the BASELINE median and thresholds, so labels mean the same thing
everywhere. The models are fitted on the training rows (1995–2014) of each record, and every score uses the baseline
inputs and targets on the validation/test days evaluable in the baseline: identical rows for both training records,
so the question is always: do the extra training days help to forecast the clean observations?
Hyperparameters, the feature set and the regressor's target form are those selected on the baseline."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from .classify import fit_hgb_classifier
from .config import REC_A, REC_B, REC_BASE, THRESHOLDS
from .metrics import BlockResampler, site_errors, to_flow
from .models import fit_hgb, predict_hgb

TRAIN_RECORDS = [REC_BASE, REC_A]          # record B adds no training value (all training values are validated)


def record_panels(q, records, make_panel):
    """One model panel per record, with the baseline median and thresholds."""
    return {rec: make_panel(q_in=q.assign(q_m3s=s)) for rec, s in records.items()}


def training_rows(pans):
    """Table 3.12: training rows and training exceedance days added by each record."""
    rows = []
    for rec, p_ in pans.items():
        t = p_.loc[p_.evaluable & p_.split.eq("train")]
        rows.append(dict(record=rec, train_rows=len(t), train_days_above_u95=int(t.y95.sum()),
                         train_days_above_u99=int(t.y99.sum())))
    return pd.DataFrame(rows)


def augmentation_grid(pans, panel, spec, best_params, B=1000, rng=None):
    """Fit the HGB regressor and the HGB classifiers on the training rows of each record in TRAIN_RECORDS and score them
    on the baseline validation and test rows. Returns (scores table, paired month-block bootstrap of the test PR-AUC
    difference, record A − Baseline)."""
    rng = rng or np.random.default_rng(0)
    for p_ in pans.values():
        assert p_[["code_site", "date"]].equals(panel[["code_site", "date"]])
    t_A, t_B = (pans[r].loc[pans[r].evaluable & pans[r].split.eq("train")] for r in (REC_A, REC_B))
    assert t_A[["code_site", "date", "y"]].equals(t_B[["code_site", "date", "y"]]), "records A and B differ on training rows"
    fitted = {}
    for rec in TRAIN_RECORDS:
        t = pans[rec].loc[pans[rec].evaluable & pans[rec].split.eq("train")]
        fitted[rec] = dict(reg=fit_hgb(t, spec),
                           cls={k: fit_hgb_classifier(t, spec.feats + [f"gap{k}", "site_cat"], k, best_params[(k, "HGB classifier")])
                                for k in THRESHOLDS},
                           prev={k: t[f"y{k}"].mean() for k in THRESHOLDS})
    rows, boot_rows, ref = [], [], {}
    for split in ("validation", "test"):
        f = panel.loc[panel.evaluable & panel.split.eq(split)]
        e_p = site_errors(f, f.q_lag1)
        for tr_rec, M in fitted.items():
            e = site_errors(f, to_flow(predict_hgb(M["reg"], f, spec), f))
            row = dict(train=tr_rec, split=split, n_rows=len(f), n_high=int((f.q_m3s > f.u95).sum()),
                       nMAE=e.nMAE.mean(), nMAE_high=e.nMAE_high.mean(),
                       skill=1 - e.nMAE.mean() / e_p.nMAE.mean(), skill_high=1 - e.nMAE_high.mean() / e_p.nMAE_high.mean())
            for k in THRESHOLDS:
                y = f[f"y{k}"].astype(int).to_numpy()
                p = M["cls"][k].predict_proba(f[spec.feats + [f"gap{k}", "site_cat"]])[:, 1]
                row[f"positives_{k}"] = int(y.sum())
                row[f"PR_AUC_{k}"] = average_precision_score(y, p)
                row[f"BSS_{k}"] = 1 - brier_score_loss(y, p) / np.mean((M["prev"][k] - y) ** 2)
                if split == "test":
                    ref.setdefault(k, dict(y=y, month=np.unique(f.date.dt.to_period("M").to_numpy(), return_inverse=True)[1]))
                    ref[k].setdefault("scores", {})[tr_rec] = p
            rows.append(row)
    for k, d in ref.items():                                      # paired bootstrap, record A vs Baseline
        rs, nb = BlockResampler(d["month"], d["y"]), int(d["month"].max()) + 1
        counts = [c for c in (np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(B)) if rs.positives(c) > 0]
        pA, pB = d["scores"][REC_A], d["scores"][REC_BASE]
        diff = np.array([rs.ap(REC_A, pA, c) - rs.ap(REC_BASE, pB, c) for c in counts])
        boot_rows.append(dict(threshold=f"Y{k}", train=REC_A,
                              dPR_AUC=average_precision_score(d["y"], pA) - average_precision_score(d["y"], pB),
                              dPR_AUC_lo=np.percentile(diff, 5), dPR_AUC_hi=np.percentile(diff, 95), P_pos=(diff > 0).mean()))
    return pd.DataFrame(rows), pd.DataFrame(boot_rows)
