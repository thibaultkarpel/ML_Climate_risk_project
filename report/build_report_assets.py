"""Build the figures and tables used by report.tex.

Re-executes ../analysis.ipynb in memory (the saved notebook is NOT modified), captures the
selected figures at print size, exports the result tables as CSV, and writes LaTeX table
fragments to report/tables/. Run from anywhere:

    python report/build_report_assets.py
    tectonic report/report.tex
"""
from pathlib import Path
import json

import nbformat
import pandas as pd
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
FIG, DATA, TAB = REPORT / "figures", REPORT / "data", REPORT / "tables"
for d in (FIG, DATA, TAB):
    d.mkdir(parents=True, exist_ok=True)

HOOK = r'''
import re as _re
import matplotlib.pyplot as _plt
_CAPTURED = {}
_show = _plt.show
def _capture_show(*args, **kwargs):
    fig = _plt.gcf()
    texts = [fig._suptitle.get_text() if fig._suptitle else ""]
    texts += [ax.get_title(loc=l) for ax in fig.axes for l in ("left", "center")]
    for t in texts:
        m = _re.search(r"Figure (\d+\.\d+)", t or "")
        if m:
            _CAPTURED.setdefault(m.group(1), fig)
            break
    return _show(*args, **kwargs)
_plt.show = _capture_show
'''

EXPORT = r'''
import json, re
import matplotlib as mpl
from pathlib import Path
OUT = Path("report")
# Export size w x h (inches) is later scaled to the text width by LaTeX; k scales all fonts.
SPEC = {
    "1.1": dict(w=3.3, h=3.4, k=0.72, clear=True, nolegend=True),
    "1.7": dict(w=6.9, h=2.5, k=0.8, drop=[1]),
    "2.3": dict(w=9.0, h=3.4, k=0.92, legend_top=True),
    "2.5": dict(w=6.2, h=4.4, k=0.95),
    "2.11": dict(w=9.5, h=4.6, k=1.0),
    "3.1": dict(w=9.0, h=3.2, k=0.85),
    "3.3": dict(w=6.7, h=2.0, k=0.78),
    "3.9": dict(w=9.5, h=4.4, k=1.0),
}
for key, o in SPEC.items():
    fig = _CAPTURED[key]
    for i in sorted(o.get("drop", []), reverse=True):
        fig.delaxes(fig.axes[i])
    if fig._suptitle is not None:
        fig._suptitle.set_text("")
    new_legend = None
    for ax in fig.axes:
        if o.get("clear"):
            ax.set_title("")
        if o.get("retitle"):
            ax.set_title(re.sub(*o["retitle"], ax.get_title(loc="left")), loc="left", fontsize=ax._left_title.get_fontsize())
        leg = ax.get_legend()
        if leg is not None and (o.get("nolegend") or o.get("legend_top")):
            if o.get("legend_top"):
                new_legend = (leg.legend_handles, [t.get_text() for t in leg.get_texts()])
            leg.remove()
    for leg in list(fig.legends):
        if o.get("nolegend"):
            leg.remove()
    if new_legend:
        fig.legend(*new_legend, loc="outside upper center", ncol=len(new_legend[1]), frameon=False)
    for t in fig.findobj(mpl.text.Text):
        s = t.get_text()
        if s.startswith("Figure "):
            t.set_text(re.sub(r"^Figure \d+\.\d+[a-z]? — ", "", s))
        for a_, b_ in o.get("subs", []):
            t.set_text(t.get_text().replace(a_, b_))
        t.set_fontsize(max(t.get_fontsize() * o["k"], 5.5))
    fig.set_size_inches(o["w"], o["h"])
    stem = "fig_" + key.replace(".", "_")
    fig.savefig(OUT / "figures" / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / "figures" / f"{stem}.png", dpi=170, bbox_inches="tight", pad_inches=0.02)

tables = {"cv": cv_tab, "abl": abl, "pooled_test": pooled_test, "cls_test": cls_test, "ev_test": ev_test, "boot": boot,
          "skill": skill, "cov_k": cov_k, "cov": cov,
          "path_reg": path_reg, "path_cls": path_cls, "fwd_test": fwd_test, "reb": reb, "dec_counts": dec_counts, "dec": dec,
          "aug": aug, "aug_boot": aug_boot, "target_tab": target_tab, "up_tab": upstream.upstream_table(up),
          "fits": fits.drop(columns="params"), "summary_net": summary_net, "quality": quality, "bias": bias,
          "units": units, "info_res": info_res, "boot2": boot2, "rf_imp": rf_imp,
          "shap_base": shap_base, "zoo_tab": zoo_tab, "zoo_ctab": zoo_ctab,
          "aug_rows": augment.training_rows(q_panels)}
for name, d in tables.items():
    d.to_csv(OUT / "data" / f"{name}.csv", index=False)
meta = dict(best_alpha=float(best_alpha), hgb={k_: str(v) for k_, v in best_hgb.items()}, hgb_target=HGB_TARGET,
            rf={k_: float(v) for k_, v in RF_PARAMS.items()}, rf_oob_r2=float(rf.oob_score_), rf_val_r2=float(r2_val),
            feature_set=best_set, variogram=dict(model=best_v.model, nugget=float(best_v.nugget), sill=float(best_v.sill),
            range_km=float(best_v.range_km)), chosen={f"{k_[0]}|{k_[1]}": v for k_, v in chosen.items()},
            cutoffs={f"{k_[0]}|{k_[1]}": float(v) for k_, v in cutoffs.items()},
            rows=dict(train=len(tr), validation=len(va), test=len(te)), smear={k_: bool(v) for k_, v in USE_SMEAR.items()},
            fwd=dict(step_reg=int(step_reg), feats_reg=feats_fwd_reg, step_cls=int(step_cls), feats_cls=feats_fwd_cls))
(OUT / "data" / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
print("captured:", sorted(_CAPTURED))
'''


def run_notebook():
    nb = nbformat.read(ROOT / "analysis.ipynb", as_version=4)
    nb.cells.insert(0, nbformat.v4.new_code_cell(HOOK))
    nb.cells.append(nbformat.v4.new_code_cell(EXPORT))
    NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    for c in nb.cells:
        for o in c.get("outputs", []):
            if o.output_type == "error":
                raise RuntimeError(f"{o.ename}: {o.evalue}")


# ---------------------------------------------------------------- LaTeX tables
SITES = ["Seine – Paris", "Loing – Épisy", "Grand Morin – Pommeuse", "Yerres – Courtomer", "Lunain – Épisy"]


def tex(s):
    return (str(s).replace("–", "--").replace("%", r"\%").replace("&", r"\&").replace("≥", r"$\geq$")
            .replace("σ", r"$\sigma$").replace("ξ", r"$\xi$").replace("×", r"$\times$").replace("_", r"\_"))


def write(name, body):
    (TAB / f"{name}.tex").write_text(body, encoding="utf-8")


def pct(x, d=1):
    return "--" if pd.isna(x) else f"{100 * x:.{d}f}\\%"


def bf(x):
    return f"\\textbf{{{x}}}"


def best(values, digits, higher=True):
    """Flags of the best value(s) of a column, compared at the displayed precision (ties all flagged; NaN never)."""
    v = pd.Series(values, dtype=float).round(digits)
    target = v.max() if higher else v.min()
    return (v == target).tolist()


def build_tables():
    rd = lambda n: pd.read_csv(DATA / f"{n}.csv")
    meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))

    # Table 1 — site audit
    units, quality, bias, cov, cov_k = rd("units"), rd("quality"), rd("bias"), rd("cov"), rd("cov_k")
    rows = []
    for i, s in enumerate(SITES):
        c = cov.loc[(cov.site == s) & (cov.split == "test")].iloc[0]
        k = cov_k.loc[(cov_k.site == s) & (cov_k.period == "test")].iloc[0]
        rows.append(f"{tex(s)} & {units.catchment_km2.iloc[i]:,.0f} & {pct(bias['rejected (all days)'].iloc[i])} & "
                    f"{pct(bias['rejected > u99'].iloc[i])} & {pct(c.valid_target / c.calendar_days, 0)} & "
                    f"{pct(k.station_proxy, 0)} / {pct(k.kriged, 0)} & {pct(c.upstream_available, 0)} \\\\")
    write("tab_sites", "\\begin{tabular}{lrrrrrr}\n\\toprule\n"
          " & & \\multicolumn{2}{c}{Rejected by the filter, 1995--2024} & Valid days & Rain available, & Upstream \\\\\n"
          "\\cmidrule(lr){3-4}\n"
          "Site & Catchment (km$^2$) & all days & days reported $>u_{99}$ & in test & test: station / kriged & available, test \\\\\n\\midrule\n"
          + "\n".join(rows).replace(",", "\\,") + "\n\\bottomrule\n\\end{tabular}\n")

    # Appendix A — upstream gauges (Section 1.7)
    ut = rd("up_tab")
    rows = []
    for _, r_ in ut.iterrows():
        if pd.isna(r_.catchment_km2):
            rows.append(f"{tex(r_.site)} & \\multicolumn{{5}}{{l}}{{\\textit{{none: upstream predictors always missing}}}} \\\\")
        else:
            rows.append(f"{tex(r_.site)} & {tex(r_.upstream_gauge)} & {r_.catchment_km2:,.0f} & {pct(r_.valid_train, 0)} & "
                        f"{pct(r_.valid_val, 0)} & {pct(r_.valid_test, 0)} \\\\")
    write("tab_up", "\\begin{tabular}{llrrrr}\n\\toprule\n & & Catchment & \\multicolumn{3}{c}{Days with a valid value} \\\\\n"
          "\\cmidrule(lr){4-6}\nSite & Upstream gauge (Hub'Eau code) & (km$^2$) & train & validation & test \\\\\n\\midrule\n"
          + "\n".join(rows).replace(",", "\\,") + "\n\\bottomrule\n\\end{tabular}\n")

    # Table 2a — kriging cross-validation
    cv = rd("cv")
    rows = [f"{tex(r.method)} & {r['MAE (mm)']:.2f} & {r['RMSE (mm)']:.2f} & {r.correlation:.3f} & "
            f"{r['MAE on days ≥ 10 mm']:.2f} & {r['bias on days ≥ 10 mm']:+.2f} \\\\" for _, r in cv.iterrows()]
    write("tab_cv", "\\begin{tabular}{lrrrrr}\n\\toprule\n & & & & \\multicolumn{2}{c}{Days $\\geq$ 10 mm} \\\\\n\\cmidrule(lr){5-6}\n"
          "Interpolator & MAE & RMSE & Corr. & MAE & Bias \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # Table 2b — rain ablation
    abl = rd("abl")
    abl = abl.loc[~abl.feature_set.isin(["Flow + season", "Flow + station rain + season", "Flow + kriged rain + season"])]
    rows = []
    b_n, b_s = best(100 * abl.nMAE, 2, higher=False), best(100 * abl.skill_high, 1)
    b_g, b_l = best(100 * abl["skill_high Grand Morin"], 0), best(100 * abl["skill_high Loing"], 0)
    for i, (_, r) in enumerate(abl.iterrows()):
        name = tex(r.feature_set) + ("$^\\ast$" if r.feature_set == meta["feature_set"] else "")
        cells = [pct(r.nMAE), f"{100 * r.skill_high:+.1f}\\%", f"{100 * r['skill_high Grand Morin']:+.0f}\\%",
                 f"{100 * r['skill_high Loing']:+.0f}\\%"]
        cells = [bf(c) if flag[i] else c for c, flag in zip(cells, [b_n, b_s, b_g, b_l])]
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    write("tab_abl", "\\begin{tabular}{lrrrr}\n\\toprule\n & nMAE & \\multicolumn{3}{c}{High-flow skill} \\\\\n"
          "\\cmidrule(lr){3-5}\nPredictors (HGB) & all days & pooled & G.\\ Morin & Loing \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # Table 3 — regression, every method (test period)
    zt = rd("zoo_tab").set_index("model")
    order = ["Persistence", "Ridge", "Elastic net", "k-nearest neighbours", "Kernel ridge (RBF)",
             "Random forest", "HGB", "XGBoost"]
    names = {"Elastic net": "Elastic net", "k-nearest neighbours": "$k$-nearest neighbours",
             "Kernel ridge (RBF)": "Kernel ridge (RBF)"}
    zt = zt.loc[order]
    flags = [best(100 * zt.val_nMAE, 1, False), best(100 * zt.test_nMAE, 1, False), best(100 * zt.test_nMAE_high, 1, False),
             best(100 * zt.test_skill, 0), best(100 * zt.test_skill_high, 0)]
    rows = []
    for i, m_ in enumerate(order):
        r_ = zt.loc[m_]
        c = [pct(r_.val_nMAE), pct(r_.test_nMAE), pct(r_.test_nMAE_high), f"{100 * r_.test_skill:+.0f}\\%",
             f"{100 * r_.test_skill_high:+.0f}\\%"]
        c = [bf(x) if fl[i] else x for x, fl in zip(c, flags)]
        rows.append(f"{names.get(m_, tex(m_))} & {c[0]} & {c[1]} & {c[2]} & {c[3]} / {c[4]} \\\\")
        if m_ in ("Persistence", "Kernel ridge (RBF)"):
            rows.append("\\addlinespace[2pt]")
    write("tab_reg", "\\begin{tabular}{lrrrr}\n\\toprule\n & val. & \\multicolumn{2}{c}{test nMAE} & test skill vs \\\\\n"
          "\\cmidrule(lr){3-4}\nModel & nMAE & all days & high flows & persistence, all / high \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # Table 4 — classification, every method (test period): one line per model, Y95 and Y99 side by side
    cls, ev, zc = rd("cls_test"), rd("ev_test"), rd("zoo_ctab")
    order = ["Persistence", "Logistic", "k-nearest neighbours", "Kernel logistic (RBF)", "Random forest", "HGB classifier",
             "XGBoost"]
    names = {"k-nearest neighbours": "$k$-nearest neighbours"}
    cells = {m_: [] for m_ in order}
    heads = []
    for thr in ["Y95", "Y99"]:
        c0 = cls.loc[cls.threshold == thr].iloc[0]
        e0 = ev.loc[ev.threshold == thr].iloc[0]
        heads.append(f"$Y_{{{thr[1:]}}}$: prevalence {pct(c0.prevalence)}, {int(e0.episodes)} episodes")
        z = zc.loc[zc.threshold == thr].set_index("model").loc[order]
        e = ev.loc[ev.threshold == thr].set_index("model").reindex(order)
        flags = [best(z.test_PR_AUC, 2), best(z.test_BSS, 2), best(100 * z.event_recall, 0),
                 best(100 * e.recall_episodes_3d_plus, 0), best(100 * z.by_onset, 0), best(z.false_alarms, 0, False)]
        for i, m_ in enumerate(order):
            r_ = z.loc[m_]
            r3 = e.loc[m_, "recall_episodes_3d_plus"]
            c = [f"{r_.test_PR_AUC:.2f}", f"{r_.test_BSS:+.2f}", pct(r_.event_recall, 0), pct(r3, 0), pct(r_.by_onset, 0),
                 f"{int(r_.false_alarms)}"]
            c = [bf(x) if fl[i] else x for x, fl in zip(c, flags)]
            rec = c[2] + ("" if pd.isna(r3) or thr == "Y99" else f" / {c[3]}")
            cells[m_].append(f"{c[0]} & {c[1]} & {rec} & {c[4]} & {c[5]}")
    rows = [f"{names.get(m_, tex(m_))} & " + " & ".join(cells[m_]) + " \\\\" for m_ in order]
    rows.insert(1, "\\addlinespace[2pt]")
    write("tab_cls", "\\begin{tabular}{lrrrrrrrrrr}\n\\toprule\n"
          f" & \\multicolumn{{5}}{{c}}{{{heads[0]}}} & \\multicolumn{{5}}{{c}}{{{heads[1]}}} \\\\\n"
          "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\n"
          " & & Brier & Episode recall & Alarm by & False & & Brier & Episode & Alarm by & False \\\\\n"
          "Model & PR-AUC & Skill Score & all / $\\geq$3 d & onset & alarms & PR-AUC & Skill Score & recall & onset & alarms \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # Table 6 — forward selection (validation path, first steps) and test check
    pr, pc, ft = rd("path_reg"), rd("path_cls"), rd("fwd_test")
    n_show = max(meta["fwd"]["step_reg"], meta["fwd"]["step_cls"]) + 1
    rows = []
    for s in range(0, n_show + 1):
        r_ = pr.loc[pr.step == s].iloc[0]
        c_ = pc.loc[pc.step == s].iloc[0]
        mark_r = "$^\\ast$" if s == meta["fwd"]["step_reg"] else ""
        mark_c = "$^\\ast$" if s == meta["fwd"]["step_cls"] else ""
        rows.append(f"{s} & {tex(r_.added)} & {pct(r_.val_nMAE, 2)}{mark_r} & {tex(c_.added)} & {c_.val_PR_AUC:.3f}{mark_c} \\\\")
    rows.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{All {int(pr.step.max())} / {int(pc.step.max())} candidates}}: "
                f"nMAE {pct(pr.val_nMAE.iloc[-1], 2)}, PR-AUC {pc.val_PR_AUC.iloc[-1]:.3f}}} \\\\")
    write("tab_fwd", ("\\begin{tabular}{rlrlr}\n\\toprule\n & \\multicolumn{2}{c}{HGB regressor} & \\multicolumn{2}{c}{HGB classifier, $Y_{95}$} \\\\\n"
                      "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nStep & added & val.\\ nMAE & added & val.\\ PR-AUC \\\\\n\\midrule\n"
                      + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n").replace("(site indicator only)", "site indicator"))

    # Table 6b — target scale and loss
    tt = rd("target_tab")
    rows = []
    for model in ["HGB", "Random forest"]:
        rows.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{model}}}}} \\\\")
        g = tt.loc[tt.model == model]
        for _, r_ in g.iterrows():
            b_all = "$^\\ast$" if r_.best_val_all_days else ""
            b_high = "$^\\dagger$" if r_.best_val_high_flow else ""
            name = (tex(r_.target).replace("log(1+Q/med)", "$\\log(1+Q/\\tilde Q)$").replace("Q/med", "$Q/\\tilde Q$")
                    .replace(" · ", ", ").replace(" (main)", " (main)"))
            rows.append(f"\\quad {name} & {pct(r_.val_nMAE)}{b_all} & {pct(r_.test_nMAE)} & {pct(r_.val_nMAE_high)}{b_high} & "
                        f"{pct(r_.test_nMAE_high)} \\\\")
    write("tab_target", "\\begin{tabular}{lrrrr}\n\\toprule\n & \\multicolumn{2}{c}{nMAE, all days} & \\multicolumn{2}{c}{nMAE, high-flow days} \\\\\n"
          "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nTarget, loss & validation & test & validation & test \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # Table 7 — rebalancing
    reb = rd("reb")
    rows = []
    for v in reb.variant.unique():
        cells = []
        for thr in ["Y95", "Y99"]:
            r_ = reb.loc[(reb.variant == v) & (reb.threshold == thr) & (reb.probabilities == "raw")].iloc[0]
            c_ = reb.loc[(reb.variant == v) & (reb.threshold == thr)]
            bss_c = c_.loc[c_.probabilities == "prior-corrected", "test_BSS"]
            p_pos = "--" if pd.isna(r_.P_dPR_AUC_pos) else f"{100 * r_.P_dPR_AUC_pos:.0f}\\%"
            cells.append(f"{r_.test_PR_AUC:.3f} & {p_pos} & {r_.test_BSS:+.2f}" + (f" / {bss_c.iloc[0]:+.2f}" if len(bss_c) else ""))
        ratio = "" if pd.isna(reb.loc[reb.variant == v, "ratio"].iloc[0]) else (
            " (" + ", ".join(f"{reb.loc[(reb.variant == v) & (reb.threshold == t), 'ratio'].iloc[0]:g}" for t in ["Y95", "Y99"]) + ")")
        rows.append(f"{tex(v)}{ratio} & " + " & ".join(cells) + " \\\\")
    write("tab_rebal", "\\begin{tabular}{lrrrrrr}\n\\toprule\n & \\multicolumn{3}{c}{$Y_{95}$} & \\multicolumn{3}{c}{$Y_{99}$} \\\\\n"
          "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nVariant (tuned ratio $Y_{95}$, $Y_{99}$) & PR-AUC & P($\\Delta>0$) & Brier Skill Score, raw / corr. & "
          "PR-AUC & P($\\Delta>0$) & Brier Skill Score, raw / corr. \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # Table 8 — declustered events
    dec = rd("dec")
    rows = []
    for thr in ["Y95", "Y99"]:
        d0 = dec.loc[dec.threshold == thr].iloc[0]
        rows.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{thr[0]}$_{{{thr[1:]}}}$: {int(d0.episodes_all)} test episodes, "
                    f"{int(d0.episodes_declustered)} after declustering}}}} \\\\")
        for _, r_ in dec.loc[(dec.threshold == thr) & (dec.model != "Regression-derived")].iterrows():
            name = tex(r_.model).replace("HGB classifier, trained on declustered events", "HGB classifier, declustered training")
            rows.append(f"\\quad {name} & {r_.PR_AUC_all:.2f} / {r_.PR_AUC_declustered:.2f} & {pct(r_.recall_all, 0)} / {pct(r_.recall_declustered, 0)} & "
                        f"{pct(r_.by_onset_all, 0)} / {pct(r_.by_onset_declustered, 0)} & {int(r_.false_alarms_declustered)} \\\\")
    write("tab_decl", "\\begin{tabular}{lrrrr}\n\\toprule\n & PR-AUC & Event recall & Alarm by onset & False-alarm \\\\\n"
          "Model & \\multicolumn{3}{c}{all episodes / declustered} & episodes \\\\\n\\midrule\n" + "\n".join(rows)
          + "\n\\bottomrule\n\\end{tabular}\n")

    # Table — lower-quality values added to the training set (Section 3.11)
    aug, ab, ar = rd("aug"), rd("aug_boot"), rd("aug_rows")
    short = lambda r: r.split(":")[0]
    rows = []
    for split in ["validation", "test"]:
        for _, r_ in aug.loc[aug.split == split].iterrows():
            lab = "Baseline (validated, good)" if short(r_.train) == "Baseline" else "+ lower-quality values"
            rows.append(f"{split.capitalize() if short(r_.train) == 'Baseline' else ''} & {lab} & {pct(r_.nMAE)} & {pct(r_.nMAE_high)} & "
                        f"{r_.PR_AUC_95:.3f} & {r_.PR_AUC_99:.3f} \\\\")
    d = {r_.threshold: r_ for _, r_ in ab.iterrows()}
    rows.append("\\midrule")
    rows.append("\\multicolumn{4}{l}{Test $\\Delta$PR-AUC, with $-$ without lower-quality values} & "
                + " & ".join(f"{d[t].dPR_AUC:+.3f}" for t in ["Y95", "Y99"]) + " \\\\")
    rows.append("\\multicolumn{4}{l}{\\quad 90\\% interval, month blocks} & "
                + " & ".join(f"[{d[t].dPR_AUC_lo:+.3f}, {d[t].dPR_AUC_hi:+.3f}]" for t in ["Y95", "Y99"]) + " \\\\")
    b_, a_ = ar.set_index(ar.record.map(short)).loc["Baseline"], ar.set_index(ar.record.map(short)).loc["A"]
    note = (f"Training rows {int(b_.train_rows):,} $\\to$ {int(a_.train_rows):,}; days above $u_{{95}}$ {int(b_.train_days_above_u95):,} $\\to$ "
            f"{int(a_.train_days_above_u95):,}; above $u_{{99}}$ {int(b_.train_days_above_u99)} $\\to$ {int(a_.train_days_above_u99)}").replace(",", "\\,")
    write("tab_aug", "\\begin{tabular}{llrrrr}\n\\toprule\n & & \\multicolumn{2}{c}{HGB regressor, nMAE} & \\multicolumn{2}{c}{PR-AUC} \\\\\n"
          "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\nScored on & Training record & all days & high flows & $Y_{95}$ & $Y_{99}$ \\\\\n\\midrule\n"
          + "\n".join(rows) + f"\n\\bottomrule\n\\multicolumn{{6}}{{l}}{{\\footnotesize {note}.}}\n\\end{{tabular}}\n")

    # Appendix — selected hyperparameters
    h = meta["hgb"]
    rows = [
        f"Variogram & {meta['variogram']['model']}, nugget {meta['variogram']['nugget']:.2f}, sill {meta['variogram']['sill']:.2f}, "
        f"practical range {meta['variogram']['range_km']:.0f} km (standardised); OK neighbourhood 50 km, $\\geq$3 gauges \\\\",
        f"Feature set (all models) & {tex(meta['feature_set'])} (+ site indicator) \\\\",
        f"Ridge & $\\alpha$ = {meta['best_alpha']:g}; median imputation + missing indicators; standardisation \\\\",
        f"Random forest & 300 trees, half-sample bootstrap, max\\_features = {meta['rf']['max_features']:g}, "
        f"min\\_samples\\_leaf = {int(meta['rf']['min_samples_leaf'])}; OOB $R^2$ {meta['rf_oob_r2']:.2f} vs validation {meta['rf_val_r2']:.2f} \\\\",
        f"HGB regressor & target = {meta['hgb_target']}, learning rate {float(h['learning_rate']):g}, {int(float(h['max_iter']))} iterations, "
        f"{int(float(h['max_leaf_nodes']))} leaves, min leaf {int(float(h['min_samples_leaf']))}, L2 = 1 \\\\",
    ]
    for key, v in meta["chosen"].items():
        k_, m_ = key.split("|")
        rows.append(f"{tex(m_)} (Y$_{{{k_}}}$) & {tex(v)}; alarm cut-off {meta['cutoffs'][key]:.3f} \\\\")
    write("tab_hyper", "\\begin{tabular}{lp{11.2cm}}\n\\toprule\nComponent & Selected on validation (2015--2019) \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    print("tables written to", TAB)


if __name__ == "__main__":
    import sys
    if "--tables-only" not in sys.argv:
        run_notebook()
    build_tables()
