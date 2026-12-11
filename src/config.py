"""Paths, fixed constants, site metadata, colour conventions and feature groups shared by all modules."""
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap

# ------------------------------------------------------------------ paths
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data-processed"          # the supplied folder (named data/processed in the brief)
RAW_DIR = ROOT / "data-raw"

# ------------------------------------------------------------------ periods and seeds
VAL_START, TEST_START = "2015-01-01", "2020-01-01"     # train 1995–2014 | validation 2015–2019 | test 2020–2024
SPLITS = ["train", "validation", "test"]
SEED = 20261129          # bootstrap by year, GEV bootstrap (one generator, consumed in this order)
SEED_B = 20261204        # complementary bootstraps (Section 3.5)

# ------------------------------------------------------------------ sites
SITE_ORDER = ["F7000001", "F4390001", "F6550001", "F4740001", "F4380002"]   # by catchment area
SITE_SHORT = {"F7000001": "Seine – Paris", "F4390001": "Loing – Épisy", "F6550001": "Grand Morin – Pommeuse",
              "F4740001": "Yerres – Courtomer", "F4380002": "Lunain – Épisy"}
SITE_LABELS = [SITE_SHORT[s] for s in SITE_ORDER]
INFLUENCE_NOTE = {
    "F7000001": "Strong all season (code 3): four upstream reservoir lakes (Yonne, Seine, Marne, Aube — last in 1990); pre-1990 series deactivated",
    "F4390001": "None / low (code 1)",
    "F6550001": "None / low (code 1)",
    "F4740001": "Low flows only (code 2)",
    "F4380002": "Code 0 (unknown) but comment: Eau de Paris abstractions upstream, probably low-to-moderate effect on floods",
}
FLOW_CLASSES = ["≤ median", "median – u95", "u95 – u99", "> u99"]

# ------------------------------------------------------------------ colours (identity never depends on rank)
SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e8e8e8"
SITE_COLOR = dict(zip(SITE_ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
MODEL_COLOR = {"Persistence": "#9c9c9c", "Ridge": "#257de0", "HGB": "#f47230",
               "Logistic": "#257de0", "HGB classifier": "#f47230", "Regression-derived": "#00b894",
               "Random forest": "#f2a600"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#f5f9fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
SPLIT_SHADE = {"validation": "#f3f3f3", "test": "#e6eefa"}
GROUP_COLOR = {"Flow": "#257de0", "Upstream": "#b5179e", "Rain": "#00b894", "Season": "#f2a600", "Site": "#9c9c9c"}

# ------------------------------------------------------------------ rainfall interpolation
NEIGH_KM, MIN_N = 50.0, 3            # ordinary-kriging neighbourhood and minimum number of gauges
VARIO_BINS_KM = (0, 64, 4.0)         # np.arange arguments of the experimental-variogram distance bins

# ------------------------------------------------------------------ predictors
RAW_FEATURES = ["q_lag1", "q_lag2", "q_lag7", "q_mean7", "q_mean30", "rain_lag2", "rain_sum3", "rain_sum7", "rain_sum30",
                "krain_lag2", "krain_sum3", "krain_sum7", "krain_sum30", "doy_sin", "doy_cos", "up_lag1", "up_lag2"]
FLOW = ["lq_lag1", "lq_lag2", "lq_lag7", "lq_mean7", "lq_mean30", "lq_change1"]
RAIN = ["lrain_lag2", "lrain_sum3", "lrain_sum7", "lrain_sum30"]
RAIN_K = ["lkrain_lag2", "lkrain_sum3", "lkrain_sum7", "lkrain_sum30"]
SEASON = ["doy_sin", "doy_cos"]
UPSTREAM = ["lup_lag1", "lup_change1", "lup_rel1"]                 # upstream discharge index (Section 1.7)
ALL = FLOW + RAIN + SEASON
REQUIRED = ["y", "lq_lag1", "lq_lag2", "lq_lag7", "lq_mean7"]       # a row is evaluable when all are known
SITE_DUM = [f"is_{s}" for s in SITE_ORDER]                          # one-hot site columns for the random forest
FEATURE_GROUP = {**{f: "Flow" for f in FLOW}, **{f: "Rain" for f in RAIN + RAIN_K}, **{f: "Season" for f in SEASON},
                 **{f: "Upstream" for f in UPSTREAM},
                 "site_cat": "Site", **{c: "Site" for c in SITE_DUM}, "gap95": "Flow", "gap99": "Flow"}
ABLATION_SETS = {"Flow only": FLOW, "Flow + season": FLOW + SEASON,
                 "Flow + station rain": FLOW + RAIN, "Flow + station rain + season": FLOW + RAIN + SEASON,
                 "Flow + kriged rain": FLOW + RAIN_K, "Flow + kriged rain + season": FLOW + RAIN_K + SEASON,
                 "Flow + upstream": FLOW + UPSTREAM, "Flow + upstream + kriged rain": FLOW + UPSTREAM + RAIN_K,
                 "Flow + upstream + kriged rain + season": FLOW + UPSTREAM + RAIN_K + SEASON}
# information sets: (lag of the latest known flow kq, lag of the latest rain day kr, lead in days)
INFO_VARIANTS = {"Baseline": (1, 2, 1), "Publication delay (1 day)": (2, 2, 1), "Lead 2 days": (2, 3, 2), "Lead 3 days": (3, 4, 3)}

# ------------------------------------------------------------------ models
MODELS = {"Persistence": "pred_pers", "Ridge": "pred_ridge", "Random forest": "pred_rf", "HGB": "pred_hgb"}
SK_MODELS = ["Ridge", "Random forest", "HGB"]
CLS_MODELS = ["Persistence", "Logistic", "HGB classifier", "Random forest"]
THRESHOLDS = (95, 99)
HGB_GRID = dict(target=["level", "change"], learning_rate=[0.05, 0.1], max_iter=[200, 500],
                max_leaf_nodes=[15, 31], min_samples_leaf=[20, 100])
RIDGE_ALPHAS = (-3, 3, 13)           # np.logspace arguments
RF_GRID = dict(max_features=[0.33, 0.66, 1.0], min_samples_leaf=[5, 20, 50])
RF_TREES = dict(n_estimators=300, max_samples=0.5)
LOGIT_C = [0.01, 0.1, 1.0, 10.0]
HGB_CLS_GRID = dict(max_iter=[200, 500], min_samples_leaf=[50, 200], max_leaf_nodes=[15, 31])
RF_CLS_GRID = dict(max_features=[0.33, 0.66], min_samples_leaf=[20, 50])

# ------------------------------------------------------------------ discharge records (Section 3.11)
REC_BASE, REC_A, REC_B = "Baseline", "A: validated, any qualification", "B: all reported values"

# ------------------------------------------------------------------ forward feature selection (Sections 2.11, 3.8)
FWD_CANDIDATES = FLOW + UPSTREAM + RAIN_K + RAIN + SEASON      # the site indicator is always in the model

# ------------------------------------------------------------------ class rebalancing (Section 3.9)
SMOTE_RATIOS = [0.1, 0.25, 0.5, 1.0]     # positives / negatives after oversampling, within each site
SMOTE_K = 5                              # nearest positive neighbours used to interpolate a synthetic day
REBAL_VARIANTS = ["No rebalancing", "SMOTE 1:1", "SMOTE, ratio tuned", "Borderline-SMOTE, ratio tuned",
                  "Random undersampling, ratio tuned", "Balanced class weights"]

# ------------------------------------------------------------------ declustered events (Section 3.10)
DECLUSTER_DAYS = 7       # an episode starting less than 7 days after the end of the previous one is dropped
