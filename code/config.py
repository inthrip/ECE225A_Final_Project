"""Shared constants: group names, feature lists, and the single random-number generator."""
import numpy as np

RNG = np.random.default_rng(225)   # one seeded generator shared by all modules (reproducible)

GROUP_ORDER = ["Control", "Parkinson", "Huntington", "ALS"]
GROUP_PREFIXES = {"control": "Control", "park": "Parkinson",
                  "hunt": "Huntington", "als": "ALS"}
FEATURES = ["stride_mean", "stride_sd", "stride_cv", "lag1", "skew",
            "ex_kurtosis", "drift_pct_per_min", "log_var_ratio"]
# diagnostics whose null value is 0 under iid / normal / stationary assumptions
ASSUMPTION_FEATURES = ["lag1", "skew", "ex_kurtosis", "drift_pct_per_min", "log_var_ratio"]

# subject metadata (data/subject_info.csv) checked as possible confounders
NUMERIC_COVARIATES = ["age", "height_m", "weight_kg", "gait_speed"]
BINARY_COVARIATES = {"gender": ("male", "m")}     # column -> (encoded name, value coded as 1)
# disease duration / severity is measured on a different scale in each disease and is 0
# for every control, so it is analysed within each disease group, not as a confounder
SEVERITY_COLUMN = "duration_severity"
SEVERITY_SCALES = {"Parkinson": "Hoehn & Yahr stage", "Huntington": "total functional capacity",
                   "ALS": "months since diagnosis"}
# covariates that are likely changed by the disease itself; adjusting for them can remove
# real disease signal, so every analysis also reports an "all except these" adjustment
DISEASE_AFFECTED_COVARIATES = ["gait_speed"]
