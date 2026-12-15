# Summary of Changes — Climate Risk v2

This document summarizes the modeling, data-pipeline, notebook, and report updates applied after auditing the project, along with the exact before-vs.-after impact on validation and test metrics. **Part 3 (Paris 13e exposure and the 1910 flood) was left untouched.**

---

## 1. Code & Notebook Changes

### 1.1 Available-gauge upstream index (`src/upstream.py`)
- **Issue:** For Seine – Paris (`F7000001`), which combines two upstream gauges (Seine at Alfortville `F4900001` and Marne at Noisiel `F6640001`), `upstream_index()` previously required *both* gauges to report (`min_count=len(codes)`). Because Noisiel stopped producing validated-good values in mid-2023 and throughout 2024 while Alfortville remained 100% available, 27.6% of Paris test days (and 30 of 64 Paris high-flow test days) had their upstream discharge set to `NaN`.
- **Change:** Updated `upstream_index()` to compute
  $$U(t) = \frac{\sum_{i \in \text{avail}(t)} Q_i(t)}{\sum_{i \in \text{avail}(t)} \text{median}_i}$$
  using frozen training medians (`1995–2014`) over whichever upstream gauges report on day $t$, returning `NaN` only if no upstream gauge reports.
- **Effect on coverage:** Paris upstream missingness dropped from **5.5% / 0.9% / 27.6%** (train / validation / test) to **0.0% / 0.0% / 0.0%**, restoring upstream discharge on all **64/64** Paris high-flow test days (up from 34/64).

### 1.2 Linear-model missingness indicators (`src/models.py`)
- **Issue:** `linear_pipeline()` passed `SimpleImputer(strategy="median", add_indicator=True)` directly into `StandardScaler()`. This created duplicate identical missingness indicators for `lup_lag1` and `lup_rel1` (since `lq_lag1` is always present on evaluable rows) and standardized binary missing flags (unlike site one-hot dummies). Under weak regularization on $Y_{99}$, the duplicated indicators collided with Paris's 2024 upstream outage and caused `Enriched Elastic net` to collapse (`PR-AUC = 0.55`, 12 false alarms).
- **Change:** Separated `MissingIndicator(features="missing-only", error_on_new=False)` from `StandardScaler()` so missing flags remain unscaled `0/1` indicators, and excluded the redundant `lup_rel1` indicator.

### 1.3 Standardized feature space for SMOTE (`src/rebalance.py`)
- **Issue:** `resample_by_site()` applied `SMOTE(k_neighbors=5)` directly on unscaled imputed features, allowing larger-range predictors (`lrain_sum7`, `lq_lag1`) to dominate Euclidean k-NN distances over smaller-scale predictors (`lq_change1`, `gap95`).
- **Change:** Fitted `StandardScaler` on training imputed features, ran SMOTE in standardized space, and inverse-transformed synthetic rows back to the original feature scale before training XGBoost.

### 1.4 Notebook housekeeping (`analysis.ipynb`)
- Fixed duplicate table captions in the 1910 flood cell (`Table 5.5` / `Table 5.6` → `Table 5.8` / `Table 5.9`).
- Re-executed `analysis.ipynb` end-to-end with `REFIT=1`, regenerating all cached fits, `results/tables/*.csv`, `results/figures/*`, and `results/models/*.joblib`.

---

## 2. Report Changes (`report/v2/report.tex` & `report/v2/report.pdf`)

- **Structure:** Moved **Decision memo** from Section 5 into the **Appendix** (`\subsection*{Decision memo}`, page 6), followed by `\subsection*{Supplementary tables and figures}` (pages 7–8), keeping the main body at 5 pages (Sections 1–4) and the full report at 8 pages.
- **Added Figure 2.2 (`fig_2_2_report.pdf`):** Added per-site test skill vs. persistence as **Figure A1** in the Appendix and cited it in Section 2's bullet on non-uniform gains and upstream data. (The precision–recall and reliability figure renumbered automatically to **Figure A2**.)
- **Rebuilt tables & synced prose:** Ran `python report/v2/build_tables.py` to refresh `report/v2/tables/*.tex`, synced all inline numbers in Sections 2–3 and the Decision memo to match the updated tables, noted median imputation + standardized SMOTE in Table A4's caption, and recompiled `report/v2/report.pdf` with `tectonic.exe`.
- **Untouched:** Section 4 (**Part 3 — Exposure in Paris 13e and the 1910 flood**) was not modified.

---

## 3. Before vs. After Results Comparison

### 3.1 Part 1 — Daily discharge forecasting (2020–2024 test)

**Validation ablation (XGBoost, Seine – Paris high-flow skill):**
- `Base + upstream`: **+13.9% → +26.4%** (+12.6 pp)
- `Enriched (kriged rain + upstream)`: **+15.5% → +22.3%** (+6.8 pp)

**Pooled test metrics (equal site weights):**

| Predictors | Model | Skill (Before → After) | Skill$_{\text{high}}$ (Before → After) | nMAE$_{\text{high}}$ (Before → After) |
|---|---|---:|---:|---:|
| Base | Elastic net | +10.2% → +10.4% | +8.8% → +8.8% | 0.298 → 0.298 |
| Enriched | Elastic net | +12.9% → +12.9% | +12.7% → **+12.9%** (+0.2 pp) | 0.286 → 0.285 |
| Enriched | Random forest | +19.7% → +19.7% | +20.6% → **+21.2%** (+0.6 pp) | 0.260 → **0.258** |
| Enriched | XGBoost | +18.9% → +18.8% | +19.6% → **+21.1%** (+1.5 pp) | 0.263 → **0.258** |

**Per-site test high-flow skill (Enriched models):**

| Site | Model | Before | After | Δ |
|---|---|---:|---:|---:|
| Seine – Paris | Elastic net | −0.8% | **+5.8%** | +6.6 pp |
| Seine – Paris | Random forest | +21.6% | **+25.9%** | +4.3 pp |
| Seine – Paris | XGBoost | +17.0% | **+19.6%** | +2.7 pp |
| Loing – Épisy | XGBoost | +56.8% | **+59.5%** | +2.7 pp |
| Grand Morin – Pommeuse | XGBoost | +21.5% | **+23.8%** | +2.3 pp |
| Lunain – Épisy | XGBoost | +30.5% | **+34.7%** | +4.1 pp |
| Yerres – Courtomer | XGBoost | +6.2% | +5.9% | −0.4 pp |

> **Paris nuance:** On the 34 high-flow test days with both upstream gauges reporting, Base and Enriched XGBoost remain close (+35% vs. +32%; RF +43% vs. +44%). On the 30 days where the Marne gauge is silent (Alfortville only), Enriched XGBoost improves from +5% to **+10%** (vs. +32% for Base), reinforcing the operational rule to fall back to the Base model whenever an upstream gauge drops out.

### 3.2 Part 2 — High-flow event detection (2020–2024 test)

| Target | Predictors | Model | PR-AUC (B → A) | BSS (B → A) | F1 (B → A) | Anticipated (B → A) | False alarms (B → A) |
|---|---|---|---:|---:|---:|---:|---:|
| $Y_{95}$ | Base | Elastic net | 0.804 → **0.806** | 0.606 → **0.607** | 0.773 → **0.774** | 30% → 30% | 19 → 20 |
| $Y_{95}$ | Enriched | Elastic net | 0.840 → **0.854** | 0.635 → **0.660** | 0.794 → **0.804** | 38% → **39%** | 20 → **19** |
| $Y_{95}$ | Enriched | Random forest | 0.892 → **0.899** | 0.703 → **0.717** | 0.795 → **0.807** | 19% → **22%** | 13 → 14 |
| $Y_{95}$ | Enriched | XGBoost | 0.913 → **0.916** | 0.742 → **0.750** | 0.831 → 0.824 | 48% → 36%\* | 21 → **11**\* |
| $Y_{99}$ | Base | Elastic net | 0.812 → 0.783 | 0.441 → **0.460** | 0.759 → 0.719 | 23% → **31%** | 1 → 3 |
| $Y_{99}$ | Enriched | Elastic net | 0.552 → **0.777** | 0.296 → **0.519** | 0.547 → **0.719** | 38% → 23% | 12 → **11** |
| $Y_{99}$ | Enriched | Random forest | 0.879 → 0.861 | 0.658 → 0.654 | 0.805 → 0.781 | 15% → 15% | 1 → 2 |
| $Y_{99}$ | Enriched | XGBoost | 0.847 → 0.833 | 0.642 → 0.630 | 0.704 → **0.711** | 15% → 15% | 3 → 5 |

- **Fixed collapse:** `Enriched Elastic net` on $Y_{99}$ recovered from `PR-AUC 0.552 → 0.777` (+0.225), `BSS 0.30 → 0.52` (+0.22), and `F1 0.55 → 0.72` (+0.17).
- **\*Operating-point shift on `Enriched XGBoost` ($Y_{95}$):** Ranking (`PR-AUC 0.916`) and calibration (`BSS 0.750`) both improved, while the frozen validation F1 cut-off rose from `0.36` to `0.49` (`min_child_weight=10` vs. `1`), nearly halving F1 false alarms (`21 → 11`, below persistence's `12`). Under the F2 cut-off (`0.09`), `Enriched XGBoost` increased detection (`48 → 49/64`) and anticipation (`67% → 70%`).

### 3.3 Class rebalancing (standardized SMOTE, test period)

| Target | Variant (raw) | PR-AUC (B → A) | Δ vs. No rebal. (After) | BSS (B → A) | False alarms (B → A) |
|---|---|---:|---:|---:|---:|
| $Y_{95}$ | SMOTE 1:1 | 0.868 → 0.865 | −0.024 | 0.35 → 0.32 | 17 → 14 |
| $Y_{95}$ | SMOTE, ratio tuned | 0.884 → 0.883 | −0.007 | 0.69 → 0.68 | 13 → 12 |
| $Y_{99}$ | SMOTE 1:1 | 0.766 → 0.757 | −0.076 | −0.89 → −0.86 | 3 → 1 |
| $Y_{99}$ | SMOTE, ratio tuned | 0.777 → **0.785** | −0.048 | −0.01 → **+0.06** | 5 → 2 |

Standardizing features before SMOTE leaves the scientific conclusion intact: rebalancing still brings no meaningful PR-AUC gain over the natural prevalence.
