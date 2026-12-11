"""Write the report's LaTeX tables from results/tables/*.csv (no model is rerun).
Run from the repository root:  python report/v2/build_tables.py"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES, OUT = ROOT / "results" / "tables", Path(__file__).resolve().parent / "tables"
SHORT = {"Persistence": "Persistence", "Elastic net": "Elastic net", "Logistic (elastic net)": "Elastic net",
         "Random forest": "Random forest", "XGBoost": "XGBoost"}


def read(name):
    return pd.read_csv(RES / f"{name}.csv")


def pct(v, signed=False, d=0):
    return "--" if pd.isna(v) else f"{v:+.{d}%}".replace("%", r"\%") if signed else f"{v:.{d}%}".replace("%", r"\%")


def f(v, d=2, signed=False):
    return "--" if pd.isna(v) else f"{v:+.{d}f}" if signed else f"{v:.{d}f}"


def n(v):
    return "--" if pd.isna(v) else f"{int(v):,}".replace(",", r"\,")


def blank_repeats(rows, cols=(0, 1)):
    """Show a label only where it changes (first rows of a block)."""
    out, prev = [], [None] * len(rows[0]) if rows else []
    for r in rows:
        r = list(r)
        for c in cols:
            if r[c] == prev[c]:
                r[c] = ""
            else:
                prev[c:] = [None] * (len(prev) - c); prev[c] = r[c]
        out.append(r)
    return out


def write(name, header, rows, cols, midrules=(), blank=()):
    rows = blank_repeats(rows, blank) if blank else rows
    rows = [[re.sub(r"(?<![A-Za-z])-(?=\d)", "−", x) for x in r] for r in rows]
    lines = [rf"\begin{{tabular}}{{{cols}}}", r"\toprule", header + r" \\", r"\midrule"]
    for i, r in enumerate(rows):
        if i in midrules:
            lines.append(r"\midrule")
        lines.append(" & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def model_label(fs, m):
    return SHORT[m] if fs == "–" else f"{SHORT[m]}"


def sites():
    t, b = read("sites"), read("rejection_bias").set_index("code_site")
    rows = [[r.site.replace("–", "--"), n(r.catchment_km2), f(r.median_m3s, 1 if r.median_m3s < 10 else 0), f(r.u95_m3s, 1 if r.u95_m3s < 100 else 0),
             f(r.u99_m3s, 1 if r.u99_m3s < 100 else 0), r["rain proxy"].split(" (")[1].rstrip(")"), pct(b.loc[r.code, "rejected > u99"])]
            for _, r in t.iterrows()]
    write("tab_sites", r"Gauge & km$^2$ & Median & $u_{95}$ & $u_{99}$ & Rain gauge & Rejected", rows, "lrrrrrr")


def regression():
    t = read("reg_test")
    rows, mids = [], []
    for i, r in t.iterrows():
        if r.features == "Enriched" and t.features.iloc[i - 1] != "Enriched":
            mids.append(len(rows))
        rows.append([r.features if r.features != "–" else "", SHORT[r.model], f(r.nMAE), f(r.nRMSE), f(r.nMAE_high),
                     pct(r.skill, True), pct(r.skill_high, True)])
    write("tab_reg", r"Predictors & Model & nMAE & nRMSE & nMAE$_{\text{high}}$ & Skill & Skill$_{\text{high}}$", rows, "llrrrrr", mids, blank=(0,))


def classification():
    d, e = read("cls_test"), read("episodes_test")
    t = d.merge(e, on=["threshold", "features", "model"])
    rows, mids = [], []
    for k in ("Y95", "Y99"):
        s = t[t.threshold == k]
        if rows:
            mids.append(len(rows))
        for _, r in s.iterrows():
            rows.append([f"$Y_{{{k[1:]}}}$", r.features if r.features != "–" else "", SHORT[r.model],
                         f(r.PR_AUC), f(r.BSS), f(r.F1), f"{int(r.detected)}/{int(r.episodes)}", pct(r.anticipated), str(int(r.false_alarm_episodes))])
    write("tab_cls", r"& Predictors & Model & PR-AUC & BSS & F1 & Detected & Anticipated & False alarms", rows, "lllrrrrrr", mids, blank=(0, 1))


def exposure():
    t = read("exposure_13")
    lab = {"Buildings (unique BD TOPO objects)": "Buildings (unique objects)", "  residential or mixed": r"\quad residential or mixed",
           "    also hosting a public facility": r"\qquad also a public facility", "    with a commercial use (BD TOPO)": r"\qquad with a commercial use",
           "  public facility only": r"\quad public facility only", "Shops and services (BDCom 2023)": "Shops and services",
           "  distinct address points": r"\quad distinct addresses", "Public facilities (points)": "Public facilities"}
    rows = [[lab[r["item"]], n(r.exposed), n(r.total), pct(r.share, d=1)] for _, r in t.iterrows()]
    write("tab_exposure", r"& Exposed & Total & Share", rows, "lrrr")
    s = read("shops_13").head(5)
    rest = read("shops_13").iloc[5:]
    rows = [[r.activity, n(r.exposed), pct(r.share_of_exposed)] for _, r in s.iterrows()]
    rows.append(["Other", n(rest.exposed.sum()), pct(rest.share_of_exposed.sum())])
    write("tab_shops", r"Shops by activity & Exposed & Share", rows, "lrr")


def flood1910():
    t = read("flood1910_scores")
    rows = []
    for sub, lab in [("good-quality rows", "Good-quality days"), ("whole flood (exploratory)", "Whole flood (exploratory)")]:
        s = t[t.subset == sub].set_index("model")
        rows.append([f"{lab} ({int(s.days.iloc[0])})"] + [f"{s.MAE[m]:.0f}" + ("" if m == "Persistence" else f" ({pct(s.skill_MAE[m], True)})")
                                                           for m in ["Persistence", "Elastic net", "Random forest", "XGBoost"]])
    write("tab_1910", r"MAE, m$^3$/s (days) & Persistence & Elastic net & Random forest & XGBoost", rows, "lrrrr")


def durations():
    d = read("detection_by_duration")
    keep = [("–", "Persistence"), ("Base", "XGBoost"), ("Enriched", "XGBoost")]
    rows, mids = [], []
    for k in ("Y95", "Y99"):
        if rows:
            mids.append(len(rows))
        for length in ("1 day", "2 days", "≥ 3 days"):
            s_ = d[(d.threshold == k) & (d.length == length)].set_index(["features", "model"])
            r0 = s_.loc[keep[0]]
            rows.append([f"$Y_{{{k[1:]}}}$", length.replace("≥", r"$\geq$"), f"{int(r0.episodes)} ({int(r0.no_forecast)})"] +
                        [f"{pct(s_.loc[kk].detected)} / {pct(s_.loc[kk].anticipated)}" for kk in keep])
    write("tab_dur", r"& Duration & Episodes (no forecast) & Persistence & XGBoost, base & XGBoost, enriched", rows, "llrrrr", mids, blank=(0,))


def insurer():
    m = read("exposure_margin")
    rows = [[r.zone.capitalize(), n(r.buildings), n(r["dwellings (≥)"]), n(r.shops), n(r["public facilities"])] for _, r in m.iterrows()]
    write("tab_margin", r"Zone & Buildings & Dwellings & Shops & Facilities", rows, "lrrrr")
    f = read("vulnerability_floors")
    rows = [[r["residential buildings"].capitalize(), n(r.buildings), n(r.dwellings)] for _, r in f.iterrows()]
    write("tab_floors", r"Exposed residential & Buildings & Dwellings", rows, "lrr")


def appendix():
    c = read("cutoff_comparison")
    c = c[(c.model != "Persistence")]
    rows, mids = [], []
    for k in ("Y95", "Y99"):
        if rows:
            mids.append(len(rows))
        for _, r in c[c.threshold == k].iterrows():
            rows.append([f"$Y_{{{k[1:]}}}$", r.features, SHORT[r.model], r.rule.replace("max ", "").replace(" on validation", ""),
                         f(r.cutoff), f(r.precision), f(r.recall), str(int(r.detected)), pct(r.anticipated), str(int(r.false_alarm_episodes))])
    write("tab_cutoff", r"& Predictors & Model & Rule & Cut-off & Precision & Recall & Detected & Anticipated & False alarms", rows, "llllrrrrrr", mids, blank=(0, 1, 2))
    q, b = read("lower_quality"), read("lower_quality_boot")
    rows = [[lab, n(r.train_rows), n(r.train_days_Y95), n(r.train_days_Y99), pct(r.validation_skill_high, True, 1), pct(r.test_skill_high, True, 1),
             f(r.test_PR_AUC_Y95, 3), f(r.test_PR_AUC_Y99, 3)] for lab, (_, r) in zip(["Clean record", "+ lower-quality values"], q.iterrows())]
    rows.append([r"$\Delta$ PR-AUC, 90\,\% CI", "", "", "", "", ""] +
                [f"{f(x.dPR_AUC, 3, True)} [{f(x.dPR_AUC_lo, 3, True)}, {f(x.dPR_AUC_hi, 3, True)}]" for _, x in b.iterrows()])
    write("tab_quality", r"Training record & Rows & $Y_{95}$ days & $Y_{99}$ days & Skill$_{\text{high}}$ val. & Skill$_{\text{high}}$ test & PR-AUC $Y_{95}$ & PR-AUC $Y_{99}$",
          rows, "lrrrrrrr", [2])
    r = read("rebalancing")
    r = r[(r.probabilities == "raw") | (r.variant == "No rebalancing")]
    rows, mids = [], []
    for k in ("Y95", "Y99"):
        if rows:
            mids.append(len(rows))
        for _, x in r[r.threshold == k].iterrows():
            rows.append([f"$Y_{{{k[1:]}}}$", x.variant, f(x.test_PR_AUC, 3), f(x.dPR_AUC, 3, True), f(x.test_BSS), f(x.mean_prob, 3)])
    write("tab_rebal", r"& Training set & PR-AUC & $\Delta$ & BSS (raw) & Mean prob.", rows, "llrrrr", mids, blank=(0,))
    a = read("ablation")
    rows = [[x.feature_set, str(int(x.n_predictors)), pct(x.skill, True, 1), pct(x.skill_high, True, 1), pct(x["skill_high Seine"], True, 1)] for _, x in a.iterrows()]
    write("tab_ablation", r"Predictor set (XGBoost, validation) & $p$ & Skill & Skill$_{\text{high}}$ & Skill$_{\text{high}}$ Paris", rows, "lrrrr")


if __name__ == "__main__":
    sites(); regression(); classification(); exposure(); flood1910(); durations(); insurer(); appendix()
    print("tables written to", OUT)
