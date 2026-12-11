"""Section 4: test-period summary of Parts 1 and 2, one column per model and feature set."""
import pandas as pd

from .config import THRESHOLDS


def _col(features, model):
    model = "Elastic net" if model.startswith("Logistic") else model          # same family in Parts 1 and 2
    return model if features == "–" else f"{model} ({features.lower()})"


def summary_table(pooled_test, daily, episodes):
    """Rows: indicators; columns: persistence, then each learned model with base / enriched predictors."""
    rows = {}
    for r in pooled_test.itertuples():
        c = _col(r.features, r.model)
        rows.setdefault(("Part 1", "nMAE, all days (/ median)"), {})[c] = r.nMAE
        rows.setdefault(("Part 1", "nMAE, high-flow days (/ u95)"), {})[c] = r.nMAE_high
    for k in THRESHOLDS:
        for r in daily.loc[daily.threshold.eq(f"Y{k}")].itertuples():
            c = _col(r.features, r.model)
            rows.setdefault((f"Part 2, Y{k}", "PR-AUC"), {})[c] = r.PR_AUC
            rows.setdefault((f"Part 2, Y{k}", "F1 at frozen cut-off"), {})[c] = r.F1
        for r in episodes.loc[episodes.threshold.eq(f"Y{k}")].itertuples():
            c = _col(r.features, r.model)
            rows.setdefault((f"Part 2, Y{k}", "episode recall"), {})[c] = r.recall
            rows.setdefault((f"Part 2, Y{k}", "episodes anticipated"), {})[c] = r.anticipated
            rows.setdefault((f"Part 2, Y{k}", "false-alarm episodes"), {})[c] = r.false_alarm_episodes
    tab = pd.DataFrame.from_dict(rows, orient="index")
    tab.index = pd.MultiIndex.from_tuples(tab.index, names=["part", "indicator"])
    return tab
