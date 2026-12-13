"""Part 2: classifiers for Y95 / Y99, daily and episode scores, bootstraps (Sections 3.1–3.5).

Episodes are runs of consecutive exceedance days at a site. A run that starts less than DECLUSTER_DAYS days after
the end of the previous one belongs to the same flood: it is not scored as a new event (declustering). Without it,
a flow dipping below the threshold for a day and rising again would count as a new 'onset' that any model,
persistence included, catches trivially.
"""
import warnings
from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from xgboost import XGBClassifier

from .config import (CLS_MODELS, DECLUSTER_DAYS, EARLY_DAYS, LOGIT_GRID, RF_CLS_GRID, RF_TREES, SITE_ORDER, SITE_SHORT, SPLITS,
                     THRESHOLDS, XGB_CLS_GRID, XGB_FIXED)
from .metrics import BlockResampler, alarm_metrics, best_f1_cutoff, decluster_flags, episode_eval, runs_of
from .models import linear_pipeline, tree_cols

EVAL_SPLITS = ["validation", "test"]
LEARNED = CLS_MODELS[1:]


# ------------------------------------------------------------------ episodes
def episode_counts(panel, min_gap=DECLUSTER_DAYS):
    """Exceedance days, runs and declustered episodes per threshold and period (all sites)."""
    rows = []
    for k in THRESHOLDS:
        for split in SPLITS:
            days = runs_n = kept = 0
            for s in SITE_ORDER:
                g = panel.loc[panel.code_site.eq(s) & panel.split.eq(split)].sort_values("date")
                runs = runs_of(pd.Series(g[f"y{k}"].eq(1).to_numpy(), index=g.date))
                days, runs_n, kept = days + int(g[f"y{k}"].sum()), runs_n + len(runs), kept + sum(decluster_flags(runs, min_gap))
            labelled = int(panel.loc[panel.split.eq(split), f"y{k}"].notna().sum())
            rows.append(dict(threshold=f"Y{k}", split=split, exceedance_days=days, prevalence=days / labelled,
                             runs=runs_n, episodes=kept, merged_runs=runs_n - kept))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ classifiers
def make_classifier(name, feats, params):
    if name == "Logistic (elastic net)":
        return linear_pipeline(feats, LogisticRegression(solver="saga", max_iter=5000, **params))
    if name == "Random forest":
        return RandomForestClassifier(**RF_TREES, n_jobs=-1, random_state=0, **params)
    return XGBClassifier(**XGB_FIXED, **params)


def _X(name, frame, feats):
    return frame if name.startswith("Logistic") else frame[tree_cols(feats)]


def fit_classifiers(tr, va, te, feats, label):
    """Fit and select (validation PR-AUC) the three learned classifiers for each threshold, using `feats` plus the
    log gap between yesterday's flow and the threshold; freeze each alarm cut-off at the value that maximises
    validation F1. Persistence alarms when yesterday's flow was above the threshold and ranks days by that gap.
    Returns probabilities, ranking scores and alarms per (threshold, model, split), the chosen settings and models."""
    frames = {"train": tr, "validation": va, "test": te}
    r = SimpleNamespace(label=label, feats=feats, probs={}, scores={}, alarms={}, params={}, cutoffs={}, models={}, grids={})
    for k in THRESHOLDS:
        cols, lab = feats + [f"gap{k}"], f"y{k}"
        ytr, yva = tr[lab].astype(int), va[lab].astype(int)
        for sp in EVAL_SPLITS:
            gap = frames[sp][f"gap{k}"].to_numpy()
            r.scores[(k, "Persistence", sp)], r.probs[(k, "Persistence", sp)] = gap, (gap > 0).astype(float)
            r.alarms[(k, "Persistence", sp)] = gap > 0
        for name, grid in [("Logistic (elastic net)", LOGIT_GRID), ("Random forest", RF_CLS_GRID)]:
            rows, best = [], None
            for values in product(*grid.values()):
                params = dict(zip(grid, values))
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always", ConvergenceWarning)
                    m = make_classifier(name, cols, params).fit(_X(name, tr, cols), ytr)
                ok = not any(issubclass(x.category, ConvergenceWarning) for x in w)
                ap = average_precision_score(yva, m.predict_proba(_X(name, va, cols))[:, 1])
                rows.append(dict(**params, converged=ok, val_PR_AUC=ap))
                if ok and (best is None or ap > best[0]):
                    best = (ap, params, m)
            r.grids[(k, name)], r.params[(k, name)], r.models[(k, name)] = pd.DataFrame(rows), best[1], best[2]
        rows, best, n_max = [], None, max(XGB_CLS_GRID["n_estimators"])
        fixed = {p: v for p, v in XGB_CLS_GRID.items() if p != "n_estimators"}
        for values in product(*fixed.values()):
            params = dict(zip(fixed, values))
            m = make_classifier("XGBoost", cols, dict(params, n_estimators=n_max)).fit(_X("XGBoost", tr, cols), ytr)
            for n in XGB_CLS_GRID["n_estimators"]:
                ap = average_precision_score(yva, m.predict_proba(_X("XGBoost", va, cols), iteration_range=(0, n))[:, 1])
                rows.append(dict(**params, n_estimators=n, val_PR_AUC=ap))
                if best is None or ap > best[0]:
                    best = (ap, dict(params, n_estimators=n))
        r.grids[(k, "XGBoost")], r.params[(k, "XGBoost")] = pd.DataFrame(rows), best[1]
        r.models[(k, "XGBoost")] = make_classifier("XGBoost", cols, best[1]).fit(_X("XGBoost", tr, cols), ytr)
        for name in LEARNED:
            m = r.models[(k, name)]
            for sp in EVAL_SPLITS:
                p = m.predict_proba(_X(name, frames[sp], cols))[:, 1]
                r.probs[(k, name, sp)] = r.scores[(k, name, sp)] = p
            r.cutoffs[(k, name)] = best_f1_cutoff(yva.to_numpy(), r.probs[(k, name, "validation")])
            for sp in EVAL_SPLITS:
                r.alarms[(k, name, sp)] = r.probs[(k, name, sp)] >= r.cutoffs[(k, name)]
    return r


def settings_table(rs):
    """Selected hyperparameters and alarm cut-offs per feature set, threshold and model."""
    return pd.DataFrame([dict(features=r.label, threshold=f"Y{k}", model=n, selected=", ".join(f"{p}={v:g}" for p, v in r.params[(k, n)].items()),
                              alarm_cutoff=r.cutoffs[(k, n)]) for r in rs for k in THRESHOLDS for n in LEARNED])


def miss_diagnosis(panel, te, ep_store, rows, early=EARLY_DAYS):
    """Why are test episodes missed? For each missed episode: no forecast could be issued in its window
    [onset − early, end] (an input of the base set missing, typically a rejected discharge value), or a forecast was
    issued but stayed below the cut-off. Also counts the floods that are not labelled at all in the test period:
    runs of days whose *reported* discharge exceeds the threshold but whose value was rejected."""
    scored = te.groupby("code_site").date.apply(set).to_dict()
    out = []
    for fs, n in rows:
        for k in THRESHOLDS:
            ev = ep_store[(fs, k, n)]
            miss = ev[~ev.detected]
            no_fc = sum(not any(d in scored.get(r.code_site, ()) for d in pd.date_range(r.onset - pd.Timedelta(days=early), r.end))
                        for r in miss.itertuples())
            out.append(dict(threshold=f"Y{k}", features=fs, model=n, episodes=len(ev), missed=len(miss),
                            missed_no_forecast=no_fc, missed_below_cutoff=len(miss) - no_fc))
    t = pd.DataFrame(out)
    p = panel.loc[panel.split.eq("test")]
    hidden = {}
    for k in THRESHOLDS:
        flag = p.q_m3s.isna() & (p.q_reported_m3s > p[f"u{k}"])
        hidden[f"Y{k}"] = sum(len(runs_of(g.set_index("date").f.astype(bool))) for _, g in p.assign(f=flag).groupby("code_site"))
    return t.assign(rejected_flood_runs=t.threshold.map(hidden))


def episode_list(te, ep_store, early=EARLY_DAYS):
    """All scored test episodes, one row per (feature set, threshold, model, episode), with a flag for episodes that had
    no forecast at all in their window (inputs missing)."""
    scored = te.groupby("code_site").date.apply(set).to_dict()
    out = []
    for (fs, k, n), ev in ep_store.items():
        no_fc = [not any(d in scored.get(r.code_site, ()) for d in pd.date_range(r.onset - pd.Timedelta(days=early), r.end))
                 for r in ev.itertuples()]
        out.append(ev.assign(threshold=f"Y{k}", features=fs, model=n, no_forecast=no_fc))
    return pd.concat(out, ignore_index=True)


def detection_by_duration(eps):
    """Share of episodes detected and anticipated by episode duration (1 day, 2 days, 3 days or more)."""
    d = eps.assign(length=pd.cut(eps.duration, [0, 1, 2, 10**4], labels=["1 day", "2 days", "≥ 3 days"]),
                   anticipated=eps.detected & (eps.lead >= 0))
    t = d.groupby(["threshold", "features", "model", "length"], observed=True, sort=False).agg(
        episodes=("detected", "size"), no_forecast=("no_forecast", "sum"), detected=("detected", "mean"), anticipated=("anticipated", "mean"))
    return t.reset_index()


def _clusters(runs, min_gap=DECLUSTER_DAYS):
    """Merge one site's chronological runs less than `min_gap` days apart into whole floods [(onset, last end)]."""
    out = []
    for (on, end), first in zip(runs, decluster_flags(runs, min_gap)):
        out.append((on, end)) if first else out.__setitem__(-1, (out[-1][0], end))
    return out


def episode_context(panel, eps):
    """Are short episodes isolated spikes? For each test episode (scored on its first run) by duration of that run: next to a
    day without a valid value, next to a day reported above the threshold but rejected, or followed by another exceedance < 7 days."""
    p = panel.set_index(["code_site", "date"])
    e = eps[eps.model.eq("Persistence")].copy()
    day, flags = pd.Timedelta(days=1), []
    for r in e.itertuples():
        g, k = p.loc[r.code_site], r.threshold[1:]
        near = g.reindex([r.onset - day, r.end + day])
        later = g.loc[r.end + day:r.end + (DECLUSTER_DAYS - 1) * day, f"y{k}"].eq(1).any()
        flags.append((near.q_m3s.isna().any(), (near.q_m3s.isna() & (near.q_reported_m3s > near[f"u{k}"])).any(), later))
    e[["beside_invalid_day", "beside_rejected_exceedance", "exceeded_again_within_7_days"]] = flags
    e["isolated"] = ~e.beside_invalid_day & ~e.exceeded_again_within_7_days
    e["length"] = pd.cut(e.duration, [0, 1, 2, 10**4], labels=["1 day", "2 days", "≥ 3 days"])
    cols = ["beside_invalid_day", "beside_rejected_exceedance", "exceeded_again_within_7_days", "isolated"]
    return e.groupby(["threshold", "length"], observed=True).agg(episodes=("duration", "size"), **{c: (c, "sum") for c in cols}).reset_index()


def rejected_floods(panel):
    """Test floods reported above the threshold but rejected, merged with the same 7-day rule as the episodes;
    `unlabelled`: no valid exceedance less than 7 days away, i.e. floods absent from the evaluation."""
    p, gap, rows = panel.loc[panel.split.eq("test")], pd.Timedelta(days=DECLUSTER_DAYS), []
    for k in THRESHOLDS:
        runs_n = floods = alone = 0
        for _, g in p.groupby("code_site"):
            g = g.set_index("date")
            rej = runs_of(g.q_m3s.isna() & (g.q_reported_m3s > g[f"u{k}"]))
            lab, cl = runs_of(g[f"y{k}"].eq(1)), _clusters(rej)
            runs_n, floods = runs_n + len(rej), floods + len(cl)
            alone += sum(not any(a - d < gap and c - b < gap for c, d in lab) for a, b in cl)
        rows.append(dict(threshold=f"Y{k}", rejected_runs=runs_n, rejected_floods=floods, unlabelled=alone))
    return pd.DataFrame(rows)


def whole_flood_detection(panel, te, rs, early=EARLY_DAYS):
    """Sensitivity: an alarm counts until the end of the last merged run, not only of the first one."""
    rows = []
    for k in THRESHOLDS:
        for fs, n, r in _rows(rs):
            hit = tot = 0
            for _, g in alarm_calendar(panel, te, r.alarms[(k, n, "test")]).groupby("code_site"):
                g = g.set_index("date").sort_index()
                for a, b in _clusters(runs_of(g[f"y{k}"].eq(1))):
                    tot, hit = tot + 1, hit + int(g.alarm.loc[a - pd.Timedelta(days=early):b].gt(0).any())
            rows.append(dict(threshold=f"Y{k}", features=fs, model=n, episodes=tot, detected_whole_flood=hit))
    return pd.DataFrame(rows)


def with_cutoff(r, va, beta):
    """Copy of a classifier result whose learned-model alarms use the cut-off maximising validation F_beta."""
    out = SimpleNamespace(**vars(r)); out.alarms, out.cutoffs = dict(r.alarms), {}
    for k in THRESHOLDS:
        for n in LEARNED:
            out.cutoffs[(k, n)] = c = best_f1_cutoff(va[f"y{k}"].astype(int).to_numpy(), r.probs[(k, n, "validation")], beta)
            for sp in EVAL_SPLITS:
                out.alarms[(k, n, sp)] = r.probs[(k, n, sp)] >= c
    return out


def cutoff_comparison(panel, tr, va, te, rs, betas=(1, 2)):
    """Appendix: the same classifiers with cut-offs chosen on validation by F1 and by F2; test daily and episode scores."""
    out = []
    for b in betas:
        rb = [with_cutoff(r, va, b) for r in rs]
        d = daily_scores(tr, te, rb)
        e = episode_table(panel, te, rb)[0].rename(columns={"recall": "episode_recall"})
        cut = pd.DataFrame([dict(threshold=f"Y{k}", features=r.label, model=n, cutoff=r.cutoffs[(k, n)])
                            for r in rb for k in THRESHOLDS for n in LEARNED])
        t = d.merge(e, on=["threshold", "features", "model"]).merge(cut, on=["threshold", "features", "model"], how="left")
        out.append(t.assign(rule=f"max F{b} on validation"))
    cols = ["threshold", "features", "model", "rule", "cutoff", "precision", "recall", "F1", "detected", "anticipated", "false_alarm_episodes"]
    return pd.concat(out)[cols].sort_values(["threshold", "features", "model", "rule"], kind="stable").reset_index(drop=True)


# ------------------------------------------------------------------ test scores
def _rows(rs):
    """(feature-set label, model, result) for persistence once, then every learned model of every feature set."""
    yield "–", "Persistence", rs[0]
    for r in rs:
        for n in LEARNED:
            yield r.label, n, r


def daily_scores(tr, te, rs):
    """Pooled daily test scores: PR-AUC (average precision), Brier skill score against the training prevalence, and
    precision / recall / F1 of the alarms at the frozen cut-off."""
    rows = []
    for k in THRESHOLDS:
        y = te[f"y{k}"].astype(int).to_numpy()
        brier_ref = np.mean((tr[f"y{k}"].mean() - y) ** 2)
        for fs, n, r in _rows(rs):
            p, sc, al = r.probs[(k, n, "test")], r.scores[(k, n, "test")], r.alarms[(k, n, "test")]
            prec, rec, f1 = alarm_metrics(y, al)
            rows.append(dict(threshold=f"Y{k}", features=fs, model=n, prevalence=y.mean(), PR_AUC=average_precision_score(y, sc),
                             BSS=1 - brier_score_loss(y, p) / brier_ref, precision=prec, recall=rec, F1=f1))
    return pd.DataFrame(rows)


def alarm_calendar(panel, te, alarms):
    """The test calendar of every site (all days, scored or not) with an alarm column (0 on unscored days)."""
    cal = panel.loc[panel.split.eq("test"), ["code_site", "date", "q_m3s", "y95", "y99"]]
    a = te[["code_site", "date"]].assign(alarm=np.asarray(alarms, float))
    return cal.merge(a, on=["code_site", "date"], how="left", validate="one_to_one").fillna({"alarm": 0})


def episode_table(panel, te, rs, min_gap=DECLUSTER_DAYS):
    """Episode scores on the full test calendar. An episode is detected if an alarm falls in [onset − 2 days, end];
    it is anticipated if the first such alarm is on or before its first day. Alarm runs touching no episode are
    false alarms. Returns the table and the episode lists {(feature set, threshold, model): DataFrame}."""
    rows, store = [], {}
    for k in THRESHOLDS:
        for fs, n, r in _rows(rs):
            ev, ae = episode_eval(alarm_calendar(panel, te, r.alarms[(k, n, "test")]), f"y{k}", "alarm", early=EARLY_DAYS, min_gap=min_gap)
            store[(fs, k, n)] = ev
            rows.append(dict(threshold=f"Y{k}", features=fs, model=n, episodes=len(ev), detected=int(ev.detected.sum()),
                             recall=ev.detected.mean(), anticipated=(ev.detected & (ev.lead >= 0)).mean(),
                             false_alarm_episodes=int((ae.status == "false alarm").sum())))
    return pd.DataFrame(rows), store


# ------------------------------------------------------------------ bootstraps over test years
def year_bootstrap(te, rs, ev_store, rng, B=1000):
    """90 % intervals (resampling the five test years with replacement) of PR-AUC, F1, episode recall and the share
    of anticipated episodes, and the paired PR-AUC difference with persistence (same resamples)."""
    years = np.arange(2020, 2025)
    year_idx = te.date.dt.year.to_numpy() - years[0]
    picks = [rng.integers(0, len(years), len(years)) for _ in range(B)]
    rows = []
    for k in THRESHOLDS:
        rs_ = BlockResampler(year_idx, te[f"y{k}"].astype(int).to_numpy())
        counts = [np.bincount(p, minlength=len(years)) for p in picks]
        ok = [i for i, c in enumerate(counts) if rs_.positives(c) > 0]
        ap_pers = np.array([rs_.ap("p", rs[0].scores[(k, "Persistence", "test")], counts[i]) for i in ok])
        for fs, n, r in _rows(rs):
            sc, al = r.scores[(k, n, "test")], r.alarms[(k, n, "test")]
            ev = ev_store[(fs, k, n)].assign(year=lambda d: d.onset.dt.year)
            n_ep = ev.groupby("year").size().reindex(years, fill_value=0).to_numpy()
            n_det = ev.groupby("year").detected.sum().reindex(years, fill_value=0).to_numpy()
            n_ant = (ev.detected & (ev.lead >= 0)).groupby(ev.year).sum().reindex(years, fill_value=0).to_numpy()
            key = f"{fs}|{n}"
            ap = np.array([rs_.ap(key, sc, counts[i]) for i in ok])
            f1 = np.array([rs_.f1(al, counts[i]) for i in ok])
            ep = np.array([n_ep[picks[i]].sum() for i in ok])
            rec = np.where(ep > 0, np.array([n_det[picks[i]].sum() for i in ok]) / np.maximum(ep, 1), np.nan)
            ant = np.where(ep > 0, np.array([n_ant[picks[i]].sum() for i in ok]) / np.maximum(ep, 1), np.nan)
            q = lambda v, p_: np.nanpercentile(v, p_)
            d = ap - ap_pers
            rows.append(dict(threshold=f"Y{k}", features=fs, model=n, resamples=len(ok),
                             PR_AUC_lo=q(ap, 5), PR_AUC_hi=q(ap, 95), F1_lo=q(f1, 5), F1_hi=q(f1, 95),
                             recall_lo=q(rec, 5), recall_hi=q(rec, 95), anticipated_lo=q(ant, 5), anticipated_hi=q(ant, 95),
                             dPR_AUC_lo=np.nan if n == "Persistence" else q(d, 5), dPR_AUC_hi=np.nan if n == "Persistence" else q(d, 95),
                             P_better=np.nan if n == "Persistence" else (d > 0).mean()))
    return pd.DataFrame(rows)


def ci_text(v, lo, hi, f):
    return "–" if pd.isna(v) else f"{v:{f}} [{lo:{f}}, {hi:{f}}]"
