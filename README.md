# ECE225A Final Project: Stride Timing in Neurodegenerative Disease

**Question.** Does stride timing carry enough statistical signal to distinguish Parkinson's disease, Huntington's disease, ALS and healthy controls? And do the standard statistical assumptions (independence, normality, constant mean and variance) fail differently in each disease?

**Data.** PhysioNet [Gait in Neurodegenerative Disease Database](https://physionet.org/content/gaitndd/1.0.0/), v1.0.0 (Hausdorff et al., 2000). After cleaning there are 63 subjects: 16 Control, 15 Parkinson's, 19 Huntington's and 13 ALS.

## Repository layout

| Path | Contents |
|---|---|
| `data/` | Raw PhysioNet recordings, cleaned stride data (`cleaned_data.csv`), and per-subject metadata (`subject_info.csv`) |
| `data_cleaning_code/` | Sensor-error checks, subject-by-subject cleaning (hunt20 is removed entirely), and an example of loading cleaned data into per-subject DataFrames |
| `statistical_analysis_code/` | Analysis pipeline: features, assumption tests, group comparisons, classifiers, confound check |
| `feature_engineering_code/` | Expanded features, gait consistency score, MLP and random-forest experiments, and SBFS runs (see below) |
| `results_csv/` | Generated feature tables, statistical test results, and classification metrics |
| `results_figs/` | Generated figures and report visualizations |
| `results_sbfs/` | Feature selection histories, candidate subsets, and associated results and plots |
| `OUTPUTS_README.md` | Column-by-column guide to the analysis outputs and original execution commands |

**Organization note.** After the experiments were completed, source files, notebooks, and generated outputs were rearranged and some files renamed to improve repository navigation. The analysis code and generated results were preserved. Some scripts and notebooks retain relative paths and filenames from the original layout. To rerun them, restore the relevant original paths in a working copy or adjust the path references. The included results can be inspected directly in the reorganized output directories.

## Original execution workflow

Requires Python 3 with numpy, pandas, scipy, scikit-learn and matplotlib (plus jupyter for the notebooks, torch for the MLP experiments, and seaborn, wfdb and joblib for additional analyses).

**Data.** The PhysioNet database is included under `data/`. The original analysis uses `data/gait-in-neurodegenerative-disease-database-1.0.0/`; waveform notebooks use `data/gaitndd/`. Step 2 reads `subject-description.txt`, so the raw files are needed even if `data/cleaned_data.csv` is already present. If `data/cleaned_data.csv` and `data/subject_info.csv` are both supplied, step 3 runs without the raw files.

The following commands document the original workflow, run from the repository root **after restoring the original layout**. They are not intended to run unchanged in the reorganized repository.

```bash
# 1. (optional) rebuild data/cleaned_data.csv from the raw files
jupyter nbconvert --to notebook --execute --inplace data_cleaning.ipynb

# 2. build the subject metadata used by the confound check
python code/make_meta.py

# 3. run the core statistical analysis; writes outputs to results/
python code/run_analysis.py
```

For the original workflow, place the cleaning notebooks at the repository root, use `code/` for `statistical_analysis_code/`, and use `feature_exploration/` for `feature_engineering_code/`. The original `results/` directory contains the contents of `results_csv/` and `results_figs/`, along with the `sbfs/` and `sbfs_confounding/` subdirectories now under `results_sbfs/`. Restore any additional original filenames referenced by individual notebooks as needed.

Step 3 originally took a few minutes (about 5 minutes on a two-core machine). Random seeds are fixed in the core pipeline. See `OUTPUTS_README.md` for options and for what each output means.

## Additional analyses (reported in the paper)

These are not run by `run_analysis.py`. They are notebooks and scripts in `feature_engineering_code/`, and several read tables written by the core analysis (for example the original `results/subject_features.csv`). Under the original layout, run the core analysis first and start Jupyter from inside `feature_exploration/` so relative paths (`../data`, `../results`) resolve. The numbering below organizes the experiments; not every notebook is required for every result.

| File | Purpose |
|---|---|
| `01_expanded_feature_extraction_55.ipynb` | Builds the expanded feature table (55 candidate features) |
| `02_mlp_feature_testing.ipynb` | Leave-one-out MLP on expanded features |
| `03_rf_feature_testing.ipynb` | Random-forest experiments on different feature sets |
| `04_rf_sbfs.ipynb` | Sequential backward floating selection over candidate features; generates candidate and history tables and plots |
| `05_waveform_full_corrections.ipynb` | Support-state waveform and contact-quality checks |
| `06_consistency_periodicity.ipynb` | Gait consistency score and diagnostic plots (reads the expanded feature table) |
| `07_rf_sbfs_confounded.ipynb` | SBFS experiments with covariate adjustment |
| `08_rf_confounded.ipynb` | Random-forest classification with covariate adjustment |
| `09_report_boxplots.ipynb` | Feature distribution and adjusted boxplots for the report |
| `LOOCV_RF.py`, `Confounding.py` | Leave-one-out random forest with fold-local median imputation and fold-local covariate adjustment (modes `none`, `without_gait_speed`, `all`) |
| `MLP.py`, `LOOCV_MLP.py` | MLP implementation and leave-one-out evaluation |
| `XX_MLP_ref.ipynb` | Reference leave-one-out MLP experiment |

## Main findings

- **Assumptions.** Independence and normality fail in every group, controls included. Lag-1 autocorrelation is positive in all groups and lowest in Huntington's. Correlated strides make the variance of 10-stride totals 1.8 to 3.0 times the independence prediction.
- **Group differences.** Stride mean, SD, CV and lag-1 autocorrelation differ across groups (Kruskal-Wallis, BH-corrected). Skew, kurtosis, drift and the variance ratio do not. Stance IQR, swing asymmetry and the gait consistency score also differ across groups.
- **Classification** (leave-one-subject-out): majority baseline 30%, single-feature rule 54%, logistic regression 57%, random forest 59%. An MLP also reaches about 59%, which suggests the features rather than the model are the bottleneck. The added features and the SBFS searches did not improve on the original eight features once seed variation and selection optimism are accounted for.
- **Confounding.** Age, gait speed and gender all differ by group (controls are mostly young women; Parkinson's and ALS are mostly older men), and gait speed tracks stride mean and variability. Stride SD, CV, stance IQR and the consistency score still differ by group after adjusting for every covariate, lag-1 only narrowly, and stride mean does not survive. The covariates alone predict group at 65% accuracy, above the stride features' 58% on the same 60 subjects, and combining them reaches 78%.
- **Accuracy after adjustment.** Removing the covariates' linear effect from the stride features before classifying (60 subjects): raw 58% (logistic regression) / 60% (random forest); all covariates removed 45% / 53%; all except gait speed 53% / 50%. Always guessing the largest group gets 30%.
- **Severity.** Within Huntington's, lower functional capacity (more impairment) goes with higher stride SD and CV and lower lag-1 correlation.

## Authors

Shannon Saad and Derrick Burton, ECE 225A, University of California San Diego.