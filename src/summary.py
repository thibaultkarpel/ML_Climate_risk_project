"""Section 4: test-period summary table of Parts 1 and 2."""
import numpy as np
import pandas as pd

from .config import THRESHOLDS

SUMMARY_COLUMNS = ["Persistence", "Ridge / Logistic", "Random forest", "HGB / HGB classifier"]


def summary_table(pooled_test, cls_test, ev_test):
    """Table 4.1: test-period summary of Parts 1 and 2 (values and formatted display)."""
    pt = pooled_test.set_index("model")
    rows = []
    for ind, col in [("nMAE all days (equal site weights, / median)", "nMAE (equal sites)"),
                     ("nMAE high-flow days (/ u95)", "nMAE high (equal sites)")]:
        rows.append({"part": "Part 1 — discharge", "indicator": ind, "Persistence": pt.loc["Persistence", col],
                     "Ridge / Logistic": pt.loc["Ridge", col], "Random forest": pt.loc["Random forest", col],
                     "HGB / HGB classifier": pt.loc["HGB", col]})
    for k in THRESHOLDS:
        c_ = cls_test.loc[cls_test.threshold.eq(f"Y{k}")].set_index("model")
        e_ = ev_test.loc[ev_test.threshold.eq(f"Y{k}")].set_index("model")
        for ind, src, col in [("PR-AUC", c_, "PR_AUC"), ("F1 at frozen cut-off", c_, "F1"),
                              ("event recall (all episodes)", e_, "event_recall"),
                              ("event recall (episodes ≥ 3 days)", e_, "recall_episodes_3d_plus"),
                              ("false-alarm episodes", e_, "false_alarm_episodes")]:
            rows.append({"part": f"Part 2 — Y{k} (prevalence {c_.prevalence.iloc[0]:.1%}, {e_.episodes.iloc[0]} episodes)",
                         "indicator": ind, "Persistence": src.loc["Persistence", col], "Ridge / Logistic": src.loc["Logistic", col],
                         "Random forest": src.loc["Random forest", col], "HGB / HGB classifier": src.loc["HGB classifier", col]})
    summary = pd.DataFrame(rows)

    def fmt_cell(row, v):
        if pd.isna(v):
            return "–"
        if "false-alarm" in row.indicator:
            return f"{v:.0f}"
        if "nMAE" in row.indicator:
            return f"{v:.1%}"
        if "recall" in row.indicator:
            return f"{v:.0%}"
        return f"{v:.2f}"
    disp = summary.copy()
    for c_ in SUMMARY_COLUMNS:
        disp[c_] = [fmt_cell(r, r[c_]) for _, r in summary.iterrows()]
    return summary, disp
