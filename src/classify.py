"""Part 2: classifiers for Y95/Y99, daily and episode scores, bootstraps, declustered events."""
from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

from .config import (CLS_MODELS, DECLUSTER_DAYS, HGB_CLS_GRID, LOGIT_C, RF_CLS_GRID, RF_TREES, SITE_DUM, SITE_ORDER,
                     SITE_SHORT, SPLITS, THRESHOLDS)
from .metrics import (BlockResampler, alarm_metrics, best_f1_cutoff, decluster_flags, dropped_episode_days, episode_eval,
                      episode_scores, episode_summary, runs_of)
from .models import cached_fit, fingerprint, linear_pipeline, register, staged_at

EVAL_SPLITS = [("validation", 1), ("test", 2)]          # (name, index in the (train, validation, test) triple)


def episode_counts(panel):
    """Table 3.1: independent episodes and exceedance days per site, threshold and period."""
    rows = []
    for k in THRESHOLDS:
        for s in SITE_ORDER:
            g = panel.loc[panel.code_site.eq(s)].set_index("date")
            for split in SPLITS:
                gs = g.loc[g.split.eq(split)]
                rows.append(dict(threshold=f"Y{k}", site=SITE_SHORT[s], split=split, episodes=len(runs_of(gs[f"y{k}"].eq(1))),
                                 positive_days=int(gs[f"y{k}"].sum()), labelled_days=int(gs[f"y{k}"].notna().sum())))
    counts = pd.DataFrame(rows)
    tab = counts.assign(cell=lambda d: d.episodes.astype(str) + " ep. / " + d.positive_days.astype(str) + " d")
    tab = tab.pivot(index="site", columns=["threshold", "split"], values="cell").reindex([SITE_SHORT[s] for s in SITE_ORDER])
    tot = counts.groupby(["threshold", "split"])[["episodes", "positive_days", "labelled_days"]].sum()
    tab.loc["All sites"] = [f"{tot.loc[c].episodes} ep. / {tot.loc[c].positive_days} d" for c in tab.columns]
    tab.loc["Prevalence"] = [f"{tot.loc[c].positive_days / tot.loc[c].labelled_days:.2%}" for c in tab.columns]
    return tab


# ------------------------------------------------------------------ classifiers
def hgb_classifier(it, msl, leaves):
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=it, min_samples_leaf=msl, max_leaf_nodes=leaves,
                                          l2_regularization=1.0, early_stopping=False, random_state=0,
                                          categorical_features="from_dtype")


def _hgb_cls_key(train, cols, k, params):
    return ("hgb_classifier", fingerprint(train, cols + [f"y{k}"]), tuple(params))


def fit_hgb_classifier(train, cols, k, params):
    """HGB classifier with the given (max_iter, min_samples_leaf, max_leaf_nodes); reuses a registered identical fit."""
    return cached_fit(_hgb_cls_key(train, cols, k, params),
                      lambda: hgb_classifier(*params).fit(train[cols], train[f"y{k}"].astype(int)))


def regression_sigma(y_va, yhat_va, lu_va):
    """σ of validation log errors on days whose forecast is within 0.5 log units of the threshold."""
    near = np.abs(yhat_va - lu_va) < 0.5
    return np.std((y_va - yhat_va)[near]), int(near.sum())


def select_classifiers(tr, va, te, spec, yhat_reg):
    """Section 3.2: fit and select (validation PR-AUC) logistic, HGB and random-forest classifiers, and freeze
    F1-optimal alarm cut-offs (`yhat_reg` is unused, kept for the call signature). HGB grids are fitted once at the
    largest max_iter and read at smaller ones from staged predictions (identical to refitting)."""
    frames = (tr, va, te)
    r = SimpleNamespace(scores={}, probs={}, alarms={}, chosen={}, cutoffs={}, best_params={}, sigma_reg={})
    for k in THRESHOLDS:
        lab, feats = f"y{k}", spec.feats + [f"gap{k}"]
        ytr, yva = tr[lab].astype(int), va[lab].astype(int)

        def store(name, pred):                 # pred(frame) -> probability; stored for validation and test
            for sp, i in EVAL_SPLITS:
                r.probs[(k, name, sp)] = r.scores[(k, name, sp)] = pred(sp, frames[i])

        # Persistence: alarm if yesterday was above the threshold; ranked by the gap to the threshold
        for sp, i in EVAL_SPLITS:
            r.scores[(k, "Persistence", sp)] = frames[i][f"gap{k}"].to_numpy()
            r.probs[(k, "Persistence", sp)] = (frames[i][f"gap{k}"] > 0).astype(float).to_numpy()
        r.cutoffs[(k, "Persistence")] = 0.5

        # Logistic regression
        best = None
        for C in LOGIT_C:
            m = linear_pipeline(feats, LogisticRegression(C=C, max_iter=5000)).fit(tr, ytr)
            pr_auc = average_precision_score(yva, m.predict_proba(va)[:, 1])
            if best is None or pr_auc > best[0]:
                best = (pr_auc, C, m)
        r.chosen[(k, "Logistic")] = f"C = {best[1]:g}"
        store("Logistic", lambda sp, f, m=best[2]: m.predict_proba(f)[:, 1])

        # HGB classifier (one fit per (min_samples_leaf, max_leaf_nodes), read at each max_iter)
        cols = feats + ["site_cat"]
        iters = sorted(HGB_CLS_GRID["max_iter"])
        fitted, p_va = {}, {}
        for msl, leaves in product(HGB_CLS_GRID["min_samples_leaf"], HGB_CLS_GRID["max_leaf_nodes"]):
            fitted[(msl, leaves)] = m = hgb_classifier(iters[-1], msl, leaves).fit(tr[cols], ytr)
            for it, p in _staged_proba(m, va[cols], iters).items():
                p_va[(it, msl, leaves)] = p
        best = None
        for params in product(*HGB_CLS_GRID.values()):
            pr_auc = average_precision_score(yva, p_va[params])
            if best is None or pr_auc > best[0]:
                best = (pr_auc, params)
        it, msl, leaves = best[1]
        m = fitted[(msl, leaves)]
        r.chosen[(k, "HGB classifier")] = "max_iter={}, min_samples_leaf={}, max_leaf_nodes={}".format(*best[1])
        r.best_params[(k, "HGB classifier")] = best[1]
        if it == iters[-1]:
            register(_hgb_cls_key(tr, cols, k, best[1]), m)
        store("HGB classifier", lambda sp, f: p_va[best[1]] if sp == "validation" else _staged_proba(m, f[cols], [it])[it])

        # Random-forest classifier
        cols_rf = feats + SITE_DUM
        best = None
        for mf, msl in product(*RF_CLS_GRID.values()):
            m = RandomForestClassifier(**RF_TREES, max_features=mf, min_samples_leaf=msl, n_jobs=-1, random_state=0).fit(tr[cols_rf], ytr)
            pr_auc = average_precision_score(yva, m.predict_proba(va[cols_rf])[:, 1])
            if best is None or pr_auc > best[0]:
                best = (pr_auc, (mf, msl), m)
        r.chosen[(k, "Random forest")] = "max_features={}, min_samples_leaf={}".format(*best[1])
        r.best_params[(k, "Random forest")] = best[1]
        store("Random forest", lambda sp, f, m=best[2]: m.predict_proba(f[cols_rf])[:, 1])

        for name in CLS_MODELS[1:]:
            r.cutoffs[(k, name)] = best_f1_cutoff(yva, r.probs[(k, name, "validation")])
        for name in CLS_MODELS:
            for sp, _ in EVAL_SPLITS:
                p = r.probs[(k, name, sp)]
                r.alarms[(k, name, sp)] = (p > 0.5) if name == "Persistence" else (p >= r.cutoffs[(k, name)])
    r.table = pd.DataFrame([dict(threshold=f"Y{k}", model=m_, selected=r.chosen[(k, m_)], alarm_cutoff=r.cutoffs[(k, m_)])
                            for k in THRESHOLDS for m_ in CLS_MODELS[1:]])
    return r


def _staged_proba(model, X, stages):
    return staged_at(model, X, stages, proba=True)


# ------------------------------------------------------------------ test scores
def daily_scores(tr, te, r):
    """Table 3.3: pooled daily scores (PR-AUC, Brier skill vs training climatology, alarm precision/recall/F1)."""
    rows = []
    for k in THRESHOLDS:
        y = te[f"y{k}"].astype(int).to_numpy()
        brier_clim = np.mean((tr[f"y{k}"].mean() - y) ** 2)
        for name in CLS_MODELS:
            p, sc, al = r.probs[(k, name, "test")], r.scores[(k, name, "test")], r.alarms[(k, name, "test")]
            b = brier_score_loss(y, p)
            prec, rec, f1 = alarm_metrics(y, al)
            rows.append(dict(threshold=f"Y{k}", model=name, n=len(y), positives=int(y.sum()), prevalence=y.mean(),
                             PR_AUC=average_precision_score(y, sc), Brier=b, BSS=1 - b / brier_clim, precision=prec, recall=rec, F1=f1))
    return pd.DataFrame(rows)


def site_pr_auc(te, r):
    """Table 3.4: test PR-AUC per site."""
    rows = []
    for k in THRESHOLDS:
        y_all = te[f"y{k}"].to_numpy()
        for s in SITE_ORDER:
            msk = (te.code_site == s).to_numpy()
            y = y_all[msk]
            row = {"threshold": f"Y{k}", "site": SITE_SHORT[s], "positives": int(y.sum()), "prevalence": y.mean()}
            for name in CLS_MODELS:
                row[name] = average_precision_score(y, r.scores[(k, name, "test")][msk]) if y.sum() > 0 else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def episode_table(panel, te, r):
    """Table 3.5: episode recall, false-alarm episodes and lead time on the full test calendar.
    Adds the alarm columns a{k}_{model} to `te` and returns (ev_test, ev_store)."""
    cal = panel.loc[panel.split.eq("test"), ["code_site", "date", "q_m3s", "y95", "y99"]].copy()
    cols = {}
    for k in THRESHOLDS:
        for name in CLS_MODELS:
            cols[f"a{k}_{name}"] = r.alarms[(k, name, "test")].astype(float)
    alarms = pd.DataFrame(cols, index=te.index)
    te[list(cols)] = alarms
    cal = cal.merge(te[["code_site", "date", *cols]], on=["code_site", "date"], how="left", validate="one_to_one")
    cal[list(cols)] = cal[list(cols)].fillna(0)
    rows, store = [], {}
    for k in THRESHOLDS:
        for name in CLS_MODELS:
            ev, ae = episode_eval(cal, f"y{k}", f"a{k}_{name}")
            store[(k, name)] = ev
            det = ev.loc[ev.detected]
            rows.append(dict(threshold=f"Y{k}", model=name, episodes=len(ev), detected=int(ev.detected.sum()),
                             event_recall=ev.detected.mean(), recall_episodes_3d_plus=ev.loc[ev.duration >= 3].detected.mean(),
                             false_alarm_episodes=int((ae.status == "false alarm").sum()),
                             median_lead_days=det.lead.median() if len(det) else np.nan,
                             detected_by_onset=(det.lead >= 0).sum() / len(ev) if len(ev) else np.nan))
    return pd.DataFrame(rows), store


# ------------------------------------------------------------------ bootstraps
def year_bootstrap(te, r, ev_store, cls_test, ev_test, rng, B=1000):
    """Table 3.6: 90 % intervals of PR-AUC, F1 and event recall, resampling the five test years with replacement."""
    years = np.arange(2020, 2025)
    year_idx = te.date.dt.year.to_numpy() - years[0]
    rows = []
    for k in THRESHOLDS:
        rs = BlockResampler(year_idx, te[f"y{k}"].astype(int).to_numpy())
        for name in CLS_MODELS:
            sc, al = r.scores[(k, name, "test")], r.alarms[(k, name, "test")]
            ev = ev_store[(k, name)].assign(year=lambda d: d.onset.dt.year)
            ep_n = ev.groupby("year").size().reindex(years, fill_value=0).to_numpy()
            ep_d = ev.groupby("year").detected.sum().reindex(years, fill_value=0).to_numpy()
            res = []
            for _ in range(B):
                pick = rng.integers(0, len(years), len(years))
                counts = np.bincount(pick, minlength=len(years))
                if rs.positives(counts) == 0:
                    continue
                res.append((rs.ap(name, sc, counts), rs.f1(al, counts),
                            ep_d[pick].sum() / ep_n[pick].sum() if ep_n[pick].sum() else np.nan))
            res = np.array(res)
            q05, q95 = np.nanpercentile(res, 5, axis=0), np.nanpercentile(res, 95, axis=0)
            rows.append(dict(threshold=f"Y{k}", model=name, PR_AUC_lo=q05[0], PR_AUC_hi=q95[0], F1_lo=q05[1], F1_hi=q95[1],
                             recall_lo=q05[2], recall_hi=q95[2], valid_resamples=len(res)))
    return (pd.DataFrame(rows).merge(cls_test[["threshold", "model", "PR_AUC", "F1"]], on=["threshold", "model"])
            .merge(ev_test[["threshold", "model", "event_recall", "episodes"]], on=["threshold", "model"]))


def paired_bootstrap(te, r, ev_store, cls_test, rng, B=1000):
    """Table 3.6b: paired PR-AUC differences vs persistence (year and month blocks) and episode-bootstrap intervals."""
    years = np.arange(2020, 2025)
    blocks = {"year": te.date.dt.year.to_numpy() - years[0],
              "month": np.unique(te.date.dt.to_period("M").to_numpy(), return_inverse=True)[1]}
    rows = []
    for k in THRESHOLDS:
        y_all = te[f"y{k}"].astype(int).to_numpy()
        d_ap = {}
        for sch, blk in blocks.items():
            rs, nb = BlockResampler(blk, y_all), int(blk.max()) + 1
            diffs = {m_: [] for m_ in CLS_MODELS[1:]}
            for _ in range(B):
                counts = np.bincount(rng.integers(0, nb, nb), minlength=nb)
                if rs.positives(counts) == 0:
                    continue
                ap_p = rs.ap("Persistence", r.scores[(k, "Persistence", "test")], counts)
                for m_ in CLS_MODELS[1:]:
                    diffs[m_].append(rs.ap(m_, r.scores[(k, m_, "test")], counts) - ap_p)
            d_ap[sch] = {m_: np.array(v) for m_, v in diffs.items()}
        ev0 = ev_store[(k, "Persistence")]
        picks = rng.integers(0, len(ev0), (B, len(ev0)))
        for m_ in CLS_MODELS:
            ev_m = ev_store[(k, m_)]
            assert (ev_m.onset.to_numpy() == ev0.onset.to_numpy()).all()
            det_ = ev_m.detected.to_numpy()
            ons_ = (ev_m.detected & (ev_m.lead >= 0)).to_numpy()
            row = dict(threshold=f"Y{k}", model=m_, episodes=len(ev0),
                       recall=det_.mean(), recall_lo=np.percentile(det_[picks].mean(1), 5), recall_hi=np.percentile(det_[picks].mean(1), 95),
                       onset=ons_.mean(), onset_lo=np.percentile(ons_[picks].mean(1), 5), onset_hi=np.percentile(ons_[picks].mean(1), 95))
            for sch in blocks:
                d = d_ap[sch].get(m_)
                row.update({f"dPR_AUC_lo_{sch}": np.nan if d is None else np.percentile(d, 5),
                            f"dPR_AUC_hi_{sch}": np.nan if d is None else np.percentile(d, 95),
                            f"P_dPR_AUC_pos_{sch}": np.nan if d is None else (d > 0).mean()})
            rows.append(row)
    boot2 = pd.DataFrame(rows).merge(cls_test[["threshold", "model", "PR_AUC"]], on=["threshold", "model"])
    boot2["dPR_AUC"] = boot2.PR_AUC - boot2.threshold.map(boot2.loc[boot2.model.eq("Persistence")].set_index("threshold").PR_AUC)
    boot2.loc[boot2.model.eq("Persistence"), "dPR_AUC"] = np.nan
    return boot2


def ci_text(v, lo, hi, f):
    return "–" if pd.isna(v) else f"{v:{f}} [{lo:{f}}, {hi:{f}}]"


# ------------------------------------------------------------------ declustered events (Section 3.10)
def _dropped_days(panel, k, min_gap):
    """Exceedance days of dropped episodes, declustering each period's calendar separately (as episodes are)."""
    return pd.concat([dropped_episode_days(panel.loc[panel.split.eq(sp)], f"y{k}", min_gap) for sp in SPLITS])


def declustered_counts(panel, min_gap=DECLUSTER_DAYS):
    """Table 3.10: episodes per threshold and period before and after declustering (min_gap days)."""
    rows = []
    for k in THRESHOLDS:
        for split in SPLITS:
            n_all = n_keep = days_drop = 0
            for s in SITE_ORDER:
                g = panel.loc[panel.code_site.eq(s) & panel.split.eq(split)].sort_values("date")
                runs = runs_of(pd.Series(g[f"y{k}"].eq(1).to_numpy(), index=g.date))
                keep = decluster_flags(runs, min_gap)
                n_all, n_keep = n_all + len(runs), n_keep + sum(keep)
                days_drop += sum((e - o).days + 1 for (o, e), kp in zip(runs, keep) if not kp)
            rows.append(dict(threshold=f"Y{k}", split=split, episodes=n_all, kept=n_keep, dropped=n_all - n_keep,
                             share_dropped=1 - n_keep / n_all if n_all else np.nan, exceedance_days_dropped=days_drop))
    return pd.DataFrame(rows)


def declustered_evaluation(panel, tr, va, te, r, spec, best_params, min_gap=DECLUSTER_DAYS):
    """Table 3.11: test scores when an episode starting less than `min_gap` days after the previous one is dropped.
    Daily PR-AUC is recomputed without the exceedance days of dropped episodes, and episode scores ignore alarms
    that touch only dropped episodes. One model is added: the HGB classifier refitted without the dropped-episode
    days of the training period (alarm cut-off re-chosen on declustered validation days)."""
    rows, name_d = [], "HGB classifier, trained on declustered events"
    for k in THRESHOLDS:
        drop = _dropped_days(panel, k, min_gap)
        keep_te = ~drop.loc[te.index].to_numpy()
        y = te[f"y{k}"].astype(int).to_numpy()
        alarms = {n: r.alarms[(k, n, "test")] for n in CLS_MODELS}
        scores = {n: r.scores[(k, n, "test")] for n in CLS_MODELS}
        cols = spec.feats + [f"gap{k}", "site_cat"]
        tr_k = tr.loc[~drop.loc[tr.index].to_numpy()]
        va_keep = ~drop.loc[va.index].to_numpy()
        clf = hgb_classifier(*best_params[(k, "HGB classifier")]).fit(tr_k[cols], tr_k[f"y{k}"].astype(int))
        p_va, p_te = clf.predict_proba(va[cols])[:, 1], clf.predict_proba(te[cols])[:, 1]
        cut = best_f1_cutoff(va[f"y{k}"].astype(int).to_numpy()[va_keep], p_va[va_keep])
        alarms[name_d], scores[name_d] = p_te >= cut, p_te
        for n in [*CLS_MODELS, name_d]:
            s_all = episode_summary(*episode_scores(panel, te, alarms[n], k))
            ev_d, ae_d = episode_scores(panel, te, alarms[n], k, min_gap=min_gap)
            s_d = episode_summary(ev_d, ae_d)
            rows.append(dict(threshold=f"Y{k}", model=n,
                             PR_AUC_all=average_precision_score(y, scores[n]),
                             PR_AUC_declustered=average_precision_score(y[keep_te], scores[n][keep_te]),
                             episodes_all=s_all["episodes"], episodes_declustered=s_d["episodes"],
                             recall_all=s_all["event_recall"], recall_declustered=s_d["event_recall"],
                             recall_3d_declustered=s_d["recall_3d"],
                             by_onset_all=s_all["by_onset"], by_onset_declustered=s_d["by_onset"],
                             false_alarms_all=s_all["false_alarms"], false_alarms_declustered=s_d["false_alarms"],
                             alarms_on_dropped=int((ae_d.status == "on a dropped episode").sum())))
    return pd.DataFrame(rows)
