"""Paths, fixed constants, site metadata, colour conventions and feature groups shared by all modules."""
from pathlib import Path

import numpy as np

from matplotlib.colors import LinearSegmentedColormap

# ------------------------------------------------------------------ paths
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data-processed"          # the supplied folder (named data/processed in the brief)
RAW_DIR = ROOT / "data-raw"
RESULTS = ROOT / "results"              # tables, figures and fitted models written by analysis.ipynb

# ------------------------------------------------------------------ periods and seeds
VAL_START, TEST_START = "2015-01-01", "2020-01-01"     # train 1995–2014 | validation 2015–2019 | test 2020–2024
SPLITS = ["train", "validation", "test"]
SEED = 20261129          # year-block bootstrap (Section 3.4)
SEED_B = 20261204        # paired bootstrap and rebalancing (Sections 3.4, 3.6)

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
MODEL_COLOR = {"Persistence": "#9c9c9c", "Elastic net": "#257de0", "Logistic (elastic net)": "#257de0",
               "Random forest": "#00b894", "XGBoost": "#f47230"}   # categorical slots 1-3: validated all-pairs (CVD)
BLUES = LinearSegmentedColormap.from_list("blues", ["#f5f9fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
SPLIT_SHADE = {"validation": "#f3f3f3", "test": "#e6eefa"}
GROUP_COLOR = {"Flow": "#257de0", "Upstream": "#b5179e", "Rain": "#00b894", "Season": "#f2a600", "Site": "#9c9c9c"}

# ------------------------------------------------------------------ rainfall interpolation
NEIGH_KM, MIN_N = 50.0, 3            # ordinary-kriging neighbourhood and minimum number of gauges
VARIO_BINS_KM = (0, 64, 4.0)         # np.arange arguments of the experimental-variogram distance bins

# ------------------------------------------------------------------ predictors
RAW_FEATURES = ["q_lag1", "q_lag2", "q_lag7", "q_mean7", "rain_lag2", "rain_sum7", "krain_lag2", "krain_sum7",
                "month_sin", "month_cos", "up_lag1", "up_lag2"]
FLOW = ["lq_lag1", "lq_lag2", "lq_lag7", "lq_mean7", "lq_change1"]
SEASON = ["month_sin", "month_cos"]
RAIN = ["lrain_lag2", "lrain_sum7"]                                # station rain (local proxy)
RAIN_K = ["lkrain_lag2", "lkrain_sum7"]                            # kriged rain at the river gauge (Section 1.5)
UPSTREAM = ["lup_lag1", "lup_change1", "lup_rel1"]                 # upstream discharge index (Section 1.6)
BASE = FLOW + SEASON + RAIN                                        # the subject's starter predictors
ENRICHED = FLOW + SEASON + RAIN_K + UPSTREAM                       # extension: better rain, upstream discharge
FEATURE_SETS = {"Base": BASE, "Enriched": ENRICHED}
ABLATION_SETS = {"Flow only": FLOW, "Flow + season": FLOW + SEASON, "Base (flow + season + station rain)": BASE,
                 "Base, kriged rain": FLOW + SEASON + RAIN_K, "Base + upstream": BASE + UPSTREAM,
                 "Enriched (kriged rain + upstream)": ENRICHED}
REQUIRED = ["y", "lq_lag1", "lq_lag2", "lq_lag7", "lq_mean7"]       # a row is evaluable when all are known
SITE_DUM = [f"is_{s}" for s in SITE_ORDER]                          # one-hot site columns for the tree models
# information sets: (lag of the latest known flow kq, lag of the latest rain day kr, lead in days)
INFO_VARIANTS = {"Baseline": (1, 2, 1), "Publication delay (1 day)": (2, 2, 1), "Lead 2 days": (2, 3, 2), "Lead 3 days": (3, 4, 3)}

# ------------------------------------------------------------------ models (all predict the change of log flow)
REG_MODELS = ["Persistence", "Elastic net", "Random forest", "XGBoost"]
CLS_MODELS = ["Persistence", "Logistic (elastic net)", "Random forest", "XGBoost"]
THRESHOLDS = (95, 99)
EN_GRID = dict(alpha=list(10.0 ** np.arange(-5, 0)), l1_ratio=[0.05, 0.5, 0.95])
LOGIT_GRID = dict(alpha=[0.1, 1.0, 10.0, 100.0], l1_ratio=[0.05, 0.5, 0.95])   # alpha = 1 / C
RF_GRID = dict(max_features=[0.33, 0.66, 1.0], min_samples_leaf=[5, 20, 50])
RF_CLS_GRID = dict(max_features=[0.33, 0.66], min_samples_leaf=[20, 50])
RF_TREES = dict(n_estimators=300, max_samples=0.5)
XGB_GRID = dict(learning_rate=[0.02, 0.05, 0.1], max_depth=[3, 5, 7], min_child_weight=[1, 10], n_estimators=[100, 200, 500, 1000])
XGB_CLS_GRID = dict(learning_rate=[0.05], max_depth=[3, 5], min_child_weight=[1, 10], n_estimators=[100, 200, 500])
XGB_FIXED = dict(reg_lambda=1.0, subsample=1.0, colsample_bytree=1.0, tree_method="hist", random_state=0, n_jobs=-1)

# ------------------------------------------------------------------ class rebalancing (Section 3.6)
SMOTE_RATIOS = [0.1, 0.25, 0.5, 1.0]     # positives / negatives after oversampling, within each site
SMOTE_K = 5                              # nearest positive neighbours used to interpolate a synthetic day
REBAL_VARIANTS = ["No rebalancing", "SMOTE 1:1", "SMOTE, ratio tuned", "Random undersampling, ratio tuned",
                  "Balanced class weights"]

# ------------------------------------------------------------------ episodes (Section 3.1)
DECLUSTER_DAYS = 7       # an exceedance run starting less than 7 days after the previous one belongs to the same flood
EARLY_DAYS = 2           # an alarm up to 2 days before onset counts for the episode
