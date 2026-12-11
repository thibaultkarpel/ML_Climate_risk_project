"""Scores: regression errors (Part 1), daily and episode-level classification scores and bootstraps (Part 2)."""
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from .config import SITE_ORDER


# ------------------------------------------------------------------ Part 1
def to_flow(yhat, frame, smear=1.0):
    """Back-transform a log1p(Q / median) forecast to m³/s (optionally with a smearing factor)."""
    return np.clip(frame.q_med.to_numpy() * (np.exp(yhat) * smear - 1), 0, None)


def site_errors(frame, pred):
    """Per-site MAE/RMSE in m³/s, all days and high-flow days (Q > u95), plus normalised versions:
    all-day errors are divided by the site's training median, high-flow errors by its u95."""
    d = frame[["code_site", "q_m3s", "q_med", "u95"]].assign(e=np.asarray(pred) - frame.q_m3s.to_numpy())
    d["high"] = d.q_m3s > d.u95
    rows = []
    for s, g in d.groupby("code_site", sort=False):
        h = g.loc[g.high]
        rows.append(dict(code_site=s, n=len(g), n_high=len(h), q_med=g.q_med.iloc[0], u95=g.u95.iloc[0],
                         MAE=g.e.abs().mean(), RMSE=np.sqrt((g.e ** 2).mean()), bias=g.e.mean(),
                         MAE_high=h.e.abs().mean() if len(h) else np.nan,
                         RMSE_high=np.sqrt((h.e ** 2).mean()) if len(h) else np.nan,
                         bias_high=h.e.mean() if len(h) else np.nan))
    present = set(d.code_site.unique())
    out = pd.DataFrame(rows).set_index("code_site").reindex([s for s in SITE_ORDER if s in present])
    for m in ["MAE", "RMSE", "bias"]:
        out["n" + m] = out[m] / out.q_med
    for m in ["MAE_high", "RMSE_high", "bias_high"]:
        out["n" + m] = out[m] / out.u95
    return out


def pooled(frame, pred, metric="nMAE"):
    """Equal-weight pooled normalised metric: mean over sites of the per-site normalised error."""
    return site_errors(frame, pred)[metric].mean()


def regression_scores(frame, preds):
    """Equal-site-weight pooled nMAE (all days / median, high days / u95) and skill = 1 − nMAE / nMAE(persistence)."""
    e = {n: site_errors(frame, p_) for n, p_ in preds.items()}
    base, base_h = e["Persistence"].nMAE.mean(), e["Persistence"].nMAE_high.mean()
    return pd.DataFrame([dict(model=n, nMAE=e[n].nMAE.mean(), nMAE_high=e[n].nMAE_high.mean(),
                              skill=1 - e[n].nMAE.mean() / base, skill_high=1 - e[n].nMAE_high.mean() / base_h) for n in preds])


# ------------------------------------------------------------------ Part 2, daily scores
def average_precision(y, score):
    """PR-AUC, computed as step-wise average precision AP = Σₙ (Rₙ − Rₙ₋₁) Pₙ: the area under the precision–recall
    step curve (no trapezoidal interpolation, which would be optimistic). Bit-identical to
    sklearn.metrics.average_precision_score for binary y
    (same stable descending sort, distinct-score thresholds and summation), without its input validation."""
    order = np.argsort(score, kind="mergesort")[::-1]
    s_, y_ = score[order], np.asarray(y)[order].astype(np.float64)
    idx = np.r_[np.flatnonzero(np.diff(s_)), y_.size - 1]
    tps = np.cumsum(y_)[idx]
    return _ap_from_counts(tps, 1.0 + idx)


def _ap_from_counts(tps, n_flagged):
    precision = np.r_[(tps / n_flagged)[::-1], 1.0]
    recall = np.r_[(tps / tps[-1])[::-1], 0.0]
    return float(max(0.0, -np.sum(np.diff(recall) * precision[:-1])))


def best_f1_cutoff(y, p):
    """Probability cut-off maximising F1 (chosen on validation, then frozen)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return thr[int(np.nanargmax(f1))]


def alarm_metrics(y, alarm):
    """Precision, recall and F1 of binary alarms."""
    y, alarm = np.asarray(y).astype(bool), np.asarray(alarm).astype(bool)
    return _prf((y & alarm).sum(), (~y & alarm).sum(), (y & ~alarm).sum())


def _prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * precision * recall / (precision + recall) if (tp and np.isfinite(precision)) else 0.0
    return precision, recall, f1


# ------------------------------------------------------------------ Part 2, episodes
def runs_of(flag):
    """(start, end) dates of runs of True in a boolean Series indexed by a complete daily calendar."""
    f = flag.to_numpy(dtype=bool)
    d = np.diff(np.r_[0, f.astype(int), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    return list(zip(flag.index[starts], flag.index[ends]))


def decluster_flags(runs, min_gap_days):
    """Keep flags for one site's chronological runs [(onset, end), ...] (Section 3.10). A run is dropped when it
    starts less than `min_gap_days` days after the end of the previous run, kept or dropped: a cluster of nearby
    exceedances (including one flood split by missing days) then counts as a single event, its first run."""
    keep, prev_end = [], None
    for on, end in runs:
        keep.append(prev_end is None or (on - prev_end).days >= min_gap_days)
        prev_end = end
    return keep


def dropped_episode_days(panel, label, min_gap_days):
    """Boolean Series on `panel`'s index: True on the exceedance days of episodes dropped by declustering."""
    out = pd.Series(False, index=panel.index)
    for _, g in panel.groupby("code_site", sort=False):
        g = g.sort_values("date")
        flag = pd.Series(g[label].eq(1).to_numpy(), index=g.date)
        idx = pd.Series(g.index, index=g.date)
        for (on, end), kp in zip(runs_of(flag), decluster_flags(runs_of(flag), min_gap_days)):
            if not kp:
                out.loc[idx.loc[on:end].to_numpy()] = True
    return out


def episode_eval(df, label, alarm, early=2, min_gap=None):
    """Episodes = runs of label 1 on each site's calendar. An episode is detected if an alarm falls in
    [onset − early, end]; lead = onset − first such alarm (days). Alarm runs that touch no episode window are
    false alarms, or 'unverifiable' when the label is missing on one of their days.
    With `min_gap` (days), episodes are first declustered (decluster_flags): dropped episodes are not scored,
    and an alarm run that touches only their windows is 'on a dropped episode', neither a hit nor a false alarm."""
    ev, al_eps = [], []
    for s, g in df.groupby("code_site", sort=False):
        g = g.set_index("date").sort_index()
        lab, al = g[label], g[alarm].astype(bool)
        alarm_dates = al.index[al.to_numpy()]
        runs = runs_of(lab.eq(1))
        keep = decluster_flags(runs, min_gap) if min_gap else [True] * len(runs)
        windows, neutral = [], []
        for (on, end), kp in zip(runs, keep):
            ws = on - pd.Timedelta(days=early)
            if not kp:
                neutral.append((ws, end))
                continue
            hits = alarm_dates[(alarm_dates >= ws) & (alarm_dates <= end)]
            ev.append(dict(code_site=s, onset=on, end=end, duration=(end - on).days + 1, peak=g.loc[on:end, "q_m3s"].max(),
                           detected=len(hits) > 0, lead=(on - hits.min()).days if len(hits) else np.nan))
            windows.append((ws, end))
        for a0, a1 in runs_of(al):
            if any(a0 <= we and a1 >= ws for ws, we in windows):
                status = "matched"
            elif any(a0 <= we and a1 >= ws for ws, we in neutral):
                status = "on a dropped episode"
            elif lab.loc[a0:a1].isna().any():
                status = "unverifiable"
            else:
                status = "false alarm"
            al_eps.append(dict(code_site=s, start=a0, end=a1, status=status))
    ev_cols = ["code_site", "onset", "end", "duration", "peak", "detected", "lead"]
    return pd.DataFrame(ev, columns=ev_cols), pd.DataFrame(al_eps, columns=["code_site", "start", "end", "status"])


def episode_scores(p_full, frame, alarm, k, min_gap=None, split="test"):
    """episode_eval on a panel's full calendar of `split`; alarms are issued only on the scored rows of `frame`."""
    cal = p_full.loc[p_full.split.eq(split), ["code_site", "date", "q_m3s", f"y{k}"]]
    cal = cal.merge(frame[["code_site", "date"]].assign(alarm=np.asarray(alarm, float)), on=["code_site", "date"],
                    how="left", validate="one_to_one").fillna({"alarm": 0})
    return episode_eval(cal, f"y{k}", "alarm", min_gap=min_gap)


def episode_summary(ev, ae):
    """Event recall, recall of episodes ≥ 3 days, share alarmed by onset and false-alarm episodes."""
    det = ev.loc[ev.detected]
    return dict(episodes=len(ev), event_recall=ev.detected.mean() if len(ev) else np.nan,
                recall_3d=ev.loc[ev.duration >= 3].detected.mean() if (ev.duration >= 3).any() else np.nan,
                by_onset=(det.lead >= 0).sum() / len(ev) if len(ev) else np.nan,
                false_alarms=int((ae.status == "false alarm").sum()))


LEAD_CATS = ["≥ 1 day early", "on onset day", "1 day late", "≥ 2 days late", "missed"]


def lead_category(ev):
    """Timing of the first alarm relative to onset (Figure 3.3)."""
    return np.select([~ev.detected, ev.lead >= 1, ev.lead == 0, ev.lead == -1], ["missed", *LEAD_CATS[:3]], default=LEAD_CATS[3])


# ------------------------------------------------------------------ block bootstrap
class BlockResampler:
    """Fast block bootstrap of AP and alarm counts. A resample is a vector of block multiplicities; scores are
    sorted once, and each resample's AP is computed from weighted cumulative counts in that fixed order. The
    precision / recall arrays are the same as sklearn's on the concatenated resample, so values are identical."""

    def __init__(self, block_of_row, y):
        self.block = np.asarray(block_of_row)
        self.y = np.asarray(y).astype(np.float64)
        self._sorted = {}

    def _order(self, key, score):
        if key not in self._sorted:
            o = np.argsort(score, kind="mergesort")[::-1]
            self._sorted[key] = (o, score[o], self.y[o], self.block[o])
        return self._sorted[key]

    def ap(self, key, score, counts):
        o, s_, y_, b_ = self._order(key, score)
        w = counts[b_]
        keep = w > 0
        s_, y_, w = s_[keep], y_[keep], w[keep].astype(np.float64)
        ends = np.r_[np.flatnonzero(np.diff(s_)), s_.size - 1]
        return _ap_from_counts(np.cumsum(y_ * w)[ends], np.cumsum(w)[ends])

    def positives(self, counts):
        return float((self.y * counts[self.block]).sum())

    def f1(self, alarm, counts):
        w = counts[self.block]
        a = np.asarray(alarm, bool)
        yb = self.y.astype(bool)
        return _prf(w[yb & a].sum(), w[~yb & a].sum(), w[yb & ~a].sum())[2]
