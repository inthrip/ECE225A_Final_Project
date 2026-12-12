# Output Files Guide

This document describes every file written by `run_analysis.py` into the results folder (`results/` by default, or whatever is passed with `--out`).

**Project question:** Does stride timing carry enough statistical signal to distinguish Parkinson's, Huntington's, ALS and healthy controls, and do the standard assumptions (independence, normality, constant variance) fail differently in each disease?

**Data:** PhysioNet *Gait in Neurodegenerative Disease* database (Hausdorff et al., 2000).

## How to reproduce

Run from the repository root (the script also works from any other folder; default paths are resolved relative to the repo):

```
python code/make_meta.py          # builds data/subject_info.csv (age, gait speed, ...) from PhysioNet's subject-description.txt
python code/run_analysis.py       # reads data/cleaned_data.csv (+ data/subject_info.csv if present), writes results/
```

- `data/cleaned_data.csv` is produced by `data_cleaning.ipynb` (run it from the repo root).
- Defaults: `--data data/cleaned_data.csv`, `--meta data/subject_info.csv` (used automatically when the file exists), `--out results`.
- `--no-meta` skips the confound analysis; `--demo` runs on synthetic data to test the setup.
- Required input columns: `time`, `left_stride`, `right_stride`, `subject`.
- Metadata CSV columns used: `subject`, `age`, `height_m`, `weight_kg`, `gait_speed` (m/s) and `gender` (`m`/`f`) as covariates, plus `duration_severity` for the within-group severity check. Other columns are ignored.
- Random seeds are fixed, so permutation p-values and bootstrap CIs are reproducible for a given input file.
- Requires: numpy, pandas, scipy, scikit-learn, matplotlib.
- Other options: `--perms N` (permutations for the group-comparison and chi-square tests, default 10000), `--acc-perms N` (label permutations for the accuracy-vs-chance test, default 1000; 0 skips it) and `--artifact-k K` (artifact cutoff in robust SDs, default 5).
- Run time: about 3–4 minutes with the defaults, mostly the 10,000-permutation tests. For a quick check use `--perms 1000 --acc-perms 200`.
- **Artifact sensitivity check:** `python code/run_analysis.py --artifact-k 3.5 --out results_k3.5` reruns everything with a stricter artifact cutoff into a separate folder, so the conclusions can be compared with the default run.

## Code layout

Run `run_analysis.py`; it imports the other modules, which must sit in the same folder (`code/`). `make_meta.py` is a separate helper that builds the metadata file.

| File | Responsibility | Report section it supports |
|---|---|---|
| `config.py` | Group names, feature lists, shared seeded random generator | n/a |
| `data.py` | Loading, group assignment, artifact flagging, artifact report, synthetic demo data | Data cleaning |
| `diagnostics.py` | Per-subject statistics (lag-1, skew, kurtosis, drift, variance ratio) and variance-of-sums quantities | Assumption diagnostics; V(X+Y) demonstration |
| `stat_tests.py` | Holm/BH correction, permutation tests, Kruskal-Wallis, per-group assumption tests | Group comparisons |
| `models.py` | Baseline, single-feature, logistic regression and random forest models; leave-one-person-out evaluation; per-class metrics; accuracy permutation test; confounding analysis | Classification; confounding |
| `plotting.py` | All figures | Figures |
| `make_meta.py` | Builds `data/subject_info.csv` from PhysioNet's `subject-description.txt` (`MISSING` becomes blank; subjects removed in cleaning are dropped) | Confounding |
| `check_features.py` | Runs the confounding checks on any extra per-subject feature table | Confounding |
| `run_analysis.py` | Command-line entry point that runs the steps in order and writes the outputs | n/a |

Split of work: one partner owns `data.py`, `diagnostics.py` and `stat_tests.py`; the other owns `models.py`. Each reviews the other's files.

## Conventions used in all tables

- **Groups:** `Control`, `Parkinson`, `Huntington`, `ALS`.
- **Unit of analysis:** one row per subject. Left and right foot statistics are averaged to a single value per subject.
- **Multiple comparisons:** Where a table has both a raw and a corrected p-value, use the corrected one (`p_holm` or `q_bh`).
- **Stride units:** seconds.

---

## Tables

### `artifact_report.csv`: cleaning summary
One row per group.

| Column | Meaning |
|---|---|
| `group` | Disease group |
| `n_subjects` | Number of subjects |
| `n_strides` | Total strides examined (left + right) |
| `pct_flagged` | Percent of strides removed by the artifact rule |

**Artifact rule.** Applied per subject and per foot. A stride is flagged if it is more than 5 robust SDs (1.4826 x MAD) from the subject's median, or is shorter than 0.5 s or longer than 2.5 s. Flagged strides are set to missing (not deleted), so lag-1 correlation and block sums use only truly consecutive strides. The thresholds are our own choices.

### `subject_features.csv`: per-subject summary statistics
One row per subject. This is the input to every downstream test and model.

| Column | Meaning |
|---|---|
| `subject`, `group` | Subject ID and disease group |
| `stride_mean` | Mean stride time |
| `stride_sd` | Standard deviation of stride time |
| `stride_cv` | `stride_sd / stride_mean` (relative variability) |
| `lag1` | Lag-1 autocorrelation of consecutive strides. Independence assumption: 0 means independent |
| `skew` | Skewness. Normality assumption: 0 for symmetric |
| `ex_kurtosis` | Excess kurtosis (tail weight). Normality assumption: 0 for normal |
| `drift_pct_per_min` | Linear trend of stride time, as % of the mean per minute. Constant-mean assumption: 0 means no drift |
| `log_var_ratio` | log(variance of 2nd half / variance of 1st half). Constant-variance assumption: 0 means stable |
| `pair_var_obs` | Observed variance of X_i + X_{i+1} over consecutive stride pairs |
| `pair_var_indep` | Independent prediction, 2 x Var(X) |
| `pair_var_formula` | V(X)+V(Y)+2Cov(X,Y) with Cov estimated from lag-1 correlation, i.e. 2 x Var(X) x (1 + lag1) |
| `block_var_obs` | Observed variance of sums of 10 consecutive strides (non-overlapping blocks) |
| `block_var_indep` | Independent prediction, 10 x Var(X) |
| `pair_ratio` | `pair_var_obs / pair_var_indep` |
| `block_ratio` | `block_var_obs / block_var_indep` |

**Reading the ratios.** A ratio of 1 means variances add as if strides were independent. A ratio above 1 means correlated strides make total walking time more variable than the independent prediction.

### `assumption_failures.csv`: does each assumption fail within each group?
One row per group x diagnostic (4 x 5 = 20 rows).

| Column | Meaning |
|---|---|
| `group` | Disease group |
| `diagnostic` | One of `lag1`, `skew`, `ex_kurtosis`, `drift_pct_per_min`, `log_var_ratio` |
| `median` | Median of that diagnostic across the group's subjects |
| `p_wilcoxon_vs_0` | Wilcoxon signed-rank test of the group's values against 0 |
| `p_holm` | Holm-corrected p-value across all 20 tests (use this one) |

A small `p_holm` means the corresponding assumption is violated in that group. The sign of `median` shows the direction (e.g. positive `lag1` means long strides tend to follow long strides).

### `kruskal_wallis.csv`: do the four groups differ at all?
One row per feature (8 rows).

| Column | Meaning |
|---|---|
| `feature` | Feature tested |
| `H` | Kruskal-Wallis statistic |
| `p_kw` | Raw p-value |
| `q_bh` | Benjamini-Hochberg corrected p-value across the 8 features (use this one) |

This is an omnibus test. It says at least one group differs, not which.

### `pairwise_permutation.csv`: which groups differ?
One row per feature x group pair (8 x 6 = 48 rows).

| Column | Meaning |
|---|---|
| `feature` | Feature tested |
| `pair` | Groups compared, e.g. `Control vs ALS` |
| `median_1`, `median_2` | Median of the first and second group |
| `p_mwu` | Mann-Whitney U p-value (uncorrected, for reference) |
| `p_perm` | Permutation-test p-value on the difference in medians (10,000 permutations by default) |
| `p_holm` | Holm-corrected `p_perm` across all 48 tests (use this one) |

### `model_comparison.csv`: classification performance
One row per model, evaluated with leave-one-person-out cross-validation (one row per subject, so this equals leave-one-out).

| Column | Meaning |
|---|---|
| `model` | `Majority baseline`, `Single-feature rule`, `Logistic regression`, `Random forest` |
| `accuracy`, `accuracy_95CI` | Fraction correct, with bootstrap 95% CI |
| `balanced_acc`, `balanced_acc_95CI` | Mean per-class recall, with CI |
| `macro_F1`, `macro_F1_95CI` | Unweighted mean F1 across the 4 classes, with CI |

- **Majority baseline:** always predicts the largest group (Huntington's, 19 of 63 subjects = 30%). A model shows signal only if it clearly beats this; `accuracy_permutation_test.csv` tests that directly.
- **Single-feature rule:** a depth-2 decision tree on one feature. The feature is chosen inside each training fold, so there is no leakage.
- **Logistic regression:** multinomial, standardized features.
- **Random forest:** 500 trees, the more flexible comparison model.
- CIs come from resampling subjects' predictions 2,000 times. With roughly 60 subjects they will be wide.
- **Sample size:** these models use all 63 subjects. The confound tables below use the 60 subjects with complete metadata, so the same stride-feature model scores slightly differently there (e.g. logistic regression 57% here, 58% in `confound_models.csv`). Compare accuracies only within one table.

### `per_class_metrics.csv`: performance for each group
One row per model x group, from the same leave-one-person-out predictions as `model_comparison.csv`.

| Column | Meaning |
|---|---|
| `model`, `class` | Model and true group |
| `n` | Subjects in that group |
| `precision` | Of subjects predicted as this group, the fraction that truly are |
| `recall` | Of subjects truly in this group, the fraction predicted correctly |
| `F1` | Harmonic mean of precision and recall |

The overall accuracy hides large differences between groups, so report these alongside it. Each group has only 13–19 subjects, so per-class numbers are noisy.

### `accuracy_permutation_test.csv`: is accuracy better than chance?
For the single-feature rule and logistic regression, the group labels are shuffled 1,000 times (`--acc-perms`) and the full leave-one-person-out evaluation is redone on each shuffle. This gives a p-value for "accuracy is no better than chance" that does not rely on the bootstrap CIs. The random forest is left out because one leave-one-out run takes about 10 seconds, so 1,000 shuffles would take hours. The test uses its own random seed, so it does not change any other reported number.

| Column | Meaning |
|---|---|
| `model` | Model tested |
| `accuracy` | Observed leave-one-person-out accuracy |
| `null_mean`, `null_95th_pct` | Mean and 95th percentile of accuracy over the shuffled-label runs (what chance looks like) |
| `n_perm` | Number of shuffles |
| `p_perm` | Share of shuffles scoring at least the observed accuracy, (count + 1) / (n_perm + 1) |

### `logreg_coefficients.csv`: logistic regression weights
Rows are the 8 features, columns are the 4 classes (`ALS`, `Control`, `Huntington`, `Parkinson`). The first (unnamed) column holds the feature names. The model is fit on all subjects with standardized features, so magnitudes are comparable across features. A larger positive value pushes predictions toward that class, and a larger negative value pushes them away. These are descriptive, not significance tests.

---

## Confounding outputs (written when metadata is available, i.e. `data/subject_info.csv` exists or `--meta` is given)

**Covariates checked:** `age`, `height_m`, `weight_kg`, `gait_speed` and `male` (gender coded 1 = male, 0 = female). `duration_severity` is not treated as a confounder; see `severity_within_group.csv`.

**Missing values are excluded, not imputed.** Each test uses the subjects that have every covariate it needs, and its `n` column says how many that is. Gait speed is missing for als4 and als5 and weight for als13. Imputing a pooled mean or median would pull those ALS subjects toward the other groups, because the covariates differ by group. Imputing a group-specific value would use the very label being tested.

### `confound_associations.csv`
| Column | Meaning |
|---|---|
| `covariate` | Covariate tested |
| `test` | `KW across groups` (numeric covariate), `chi-square across groups (permutation p)` (gender), `Spearman with <feature>` (numeric) or `Mann-Whitney (rank-biserial r) with <feature>` (gender) |
| `stat` | H, chi-square, Spearman rho, or rank-biserial r (positive = feature higher in males) |
| `p` | Uncorrected p-value |
| `n` | Subjects used |
| `q_bh` | Benjamini-Hochberg corrected p, computed separately for the "across groups" rows and the covariate-vs-feature rows (use this one) |

A covariate is a plausible confounder only if it differs across groups and is also associated with a feature.

### `confound_adjusted_kw.csv`
One row per feature x adjustment: each covariate alone, `all` together, and `all_except_gait_speed` (gait speed is likely slowed by the disease itself, so this is the less conservative adjustment).

| Column | Meaning |
|---|---|
| `feature` | Feature tested |
| `adjusted_for` | Covariate whose linear effect was removed, `all`, or `all_except_gait_speed` |
| `n` | Subjects used (complete on the adjustment covariates) |
| `p_kw_raw` | Kruskal-Wallis p on the original feature, same subjects |
| `p_kw_adjusted` | Kruskal-Wallis p after regressing out the covariate(s) linearly |
| `q_bh_adjusted` | Benjamini-Hochberg corrected `p_kw_adjusted` across the 8 features within each adjustment set (use this one) |

If a feature's group difference disappears after adjustment, it may be explained by that covariate rather than disease. Because the covariates are themselves associated with group, adjusting also removes some genuine group difference, so the `all` column is a conservative (worst-case) view.

This table holds many tests (8 features x 7 adjustment sets), and `q_bh_adjusted` corrects only within each set. Treat results near the 0.05 line as suggestive rather than firm. Stride SD and CV are far below it in every adjustment; lag-1 is close to it.

### `confound_models.csv`
Logistic regression, leave-one-person-out. Every row uses the same subjects (those complete on all covariates, n = 60) so the rows are directly comparable.

| Column | Meaning |
|---|---|
| `inputs (logistic reg.)` | `<covariate> only`, `All covariates only`, `Stride features`, `Stride features + <covariate>`, `Stride features + all covariates` |
| `n` | Subjects used |
| `accuracy`, `balanced_acc` | Performance of that input set |

If covariates alone predict group well, the groups differ demographically, and part of any stride-feature result may reflect that.

### `confound_residualized_models.csv`
Leave-one-person-out accuracy when the covariates' linear effect is removed from the 8 stride features before classifying. The regression is fit on the training subjects in each fold only. Every row uses the same subjects (complete on all covariates, n = 60).

| Column | Meaning |
|---|---|
| `adjusted_for` | `none` (raw features), a single covariate, `all`, or `all_except_gait_speed` |
| `model` | `Logistic regression` or `Random forest` |
| `n` | Subjects used |
| `accuracy`, `balanced_acc` | Performance on the adjusted features |

This differs from `confound_models.csv`, which adds covariates as extra inputs rather than removing their effect.

### `severity_within_group.csv`
Disease duration/severity against each feature, within each disease group only. The PhysioNet column measures something different in each disease and is 0 for all controls, so it cannot be compared across groups.

| Column | Meaning |
|---|---|
| `group`, `severity_scale` | Disease group and what the number means there (Hoehn & Yahr stage, total functional capacity, months since diagnosis) |
| `feature`, `n` | Feature and subjects used |
| `spearman_r`, `p` | Spearman correlation and uncorrected p |
| `q_bh` | BH corrected across all 24 rows (use this one) |

For Huntington's, a lower functional capacity means more impairment, so a negative `spearman_r` means the feature rises as the disease worsens.

---

## Checking additional features: `code/check_features.py`

Runs the same confounding checks on any per-subject feature table, e.g. new features a team member computed:

```
python code/check_features.py partner_features.csv                      # all numeric columns
python code/check_features.py partner_features.csv --features a b c     # chosen columns
python code/check_features.py partner_features.csv --include-original   # also re-test the original 8, side by side
python code/check_features.py partner_features.csv --models             # + classifiers on raw vs adjusted features (a few minutes)
```

Input: a CSV with a `subject` column (`als1`, `control3`, ...) and **one row per subject**; average left/right foot values first. Outputs go to `results/feature_check/` (or `--out`):

| File | Contents |
|---|---|
| `feature_summary.csv` | One row per feature: `p_raw`/`q_raw` (Kruskal-Wallis, all subjects), `p_adjusted_all`/`q_adjusted_all` (after regressing out every covariate), `q_all_except_gait_speed` and `verdict_all_except_gait_speed`, the single covariate that weakens it most (`worst_single_covariate`, `q_worst_single`), `verdict` (for `all`), and `extreme_subjects` |
| `feature_adjusted_kw.csv` | Same format as `confound_adjusted_kw.csv`, plus `q_bh_adjusted` (BH across features within each adjustment) |
| `feature_covariate_assoc.csv` | Same format as `confound_associations.csv` |
| `feature_residualized_models.csv` | With `--models`: same format as `confound_residualized_models.csv`, for the features tested |

**Verdict:** `holds up` means q < 0.05 both before and after adjusting for all covariates; `does not hold up` means q < 0.05 before but not after; `no group difference to begin with` means q >= 0.05 before adjustment.

Notes:
- BH correction is across all features tested in one run, so adding features (e.g. `--include-original`) changes q values and can flip borderline verdicts (lag-1 is borderline).
- `extreme_subjects` lists subjects more than 5 robust SDs from a feature's median. A few such points can dominate the linear adjustment; check them for unremoved artifacts, or log-transform skewed features, before trusting that row.
- As above, adjusting for gait speed may remove genuine disease effect, so the `all` adjustment is a worst case.

---

## Figures

| File | Contents |
|---|---|
| `fig_features_by_group.png` | Boxplots with individual subjects overlaid, one panel per feature, by group. Dashed line at 0 marks the null value of each assumption diagnostic |
| `fig_variance_of_sums.png` | `pair_ratio` and `block_ratio` by group (log scale). Red dashed line at 1 is the independence prediction |
| `fig_confusion_matrices.png` | Leave-one-person-out confusion matrix for each of the four models (rows are true class, columns are predicted class) |

## Caveats to keep in mind

- Roughly 60 subjects means low power and wide confidence intervals, especially for per-class results.
- The artifact thresholds are our own choice. Check `pct_flagged` for group imbalance, because the rule may remove real irregular strides more often in highly variable groups. Skew and excess kurtosis are positive in every group, including controls; rerun with `--artifact-k 3.5` to check whether leftover outliers drive that.
- Two sample sizes appear: 63 subjects in the main analyses and 60 (complete metadata) in the confound tables.
- Confound analysis uses the metadata recorded in the PhysioNet subject description. Gait speed is likely affected by the disease itself, so adjusting for it can remove real disease signal as well as confounding.
