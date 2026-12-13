# ECE225A Final Project: Stride Timing in Neurodegenerative Disease

**Question.** Does stride timing carry enough statistical signal to distinguish Parkinson's disease, Huntington's disease, ALS and healthy controls? And do the standard statistical assumptions (independence, normality, constant mean and variance) fail differently in each disease?

**Data.** PhysioNet [Gait in Neurodegenerative Disease Database](https://physionet.org/content/gaitndd/1.0.0/), v1.0.0 (Hausdorff et al., 2000). After cleaning there are 63 subjects: 16 Control, 15 Parkinson's, 19 Huntington's and 13 ALS.

## Repository layout

| Path | Contents |
|---|---|
| `data/gait-in-neurodegenerative-disease-database-1.0.0/` | Raw PhysioNet files (`.ts` stride series, `subject-description.txt`) |
| `data/cleaned_data.csv` | Cleaned stride data, one row per stride, produced by `data_cleaning.ipynb` |
| `data/subject_info.csv` | Per-subject metadata (age, height, weight, gender, gait speed), produced by `code/make_meta.py` |
| `data_cleaning.ipynb` | Sensor-error checks and subject-by-subject cleaning (hunt20 is removed entirely) |
| `cleaned_data_load.ipynb` | Example of loading the cleaned data into a dict of per-subject DataFrames |
| `code/` | Analysis pipeline: features, assumption tests, group comparisons, classifiers, confound check |
| `code/MLP_ref.ipynb` | Leave-one-out MLP check of whether the features or the model limit accuracy |
| `feature_exploration/` | Extra analyses reported in the paper: expanded features, gait consistency score, random-forest and SBFS runs (see below) |
| `results/` | All tables and figures written by the pipeline |
| `OUTPUTS_README.md` | Column-by-column guide to every file in `results/` |

## Reproducing the results

Requires Python 3 with numpy, pandas, scipy, scikit-learn and matplotlib (plus jupyter for the notebooks, and torch for `MLP_ref.ipynb`). Run from the repository root.

**Data.** Download the PhysioNet database from the link above and place it in `data/gait-in-neurodegenerative-disease-database-1.0.0/`. Step 2 reads its `subject-description.txt`, so the raw files are needed even if `data/cleaned_data.csv` is already present. If `data/cleaned_data.csv` and `data/subject_info.csv` are both supplied, step 3 runs without the raw files.

```bash
# 1. (optional) rebuild data/cleaned_data.csv from the raw files
jupyter nbconvert --to notebook --execute --inplace data_cleaning.ipynb

# 2. build the subject metadata used by the confound check
python code/make_meta.py

# 3. run the full analysis; writes everything to results/
python code/run_analysis.py
```

Step 3 takes a few minutes (about 5 minutes on a two-core machine). Random seeds are fixed, so rerunning gives the same numbers. See `OUTPUTS_README.md` for options and for what each output means.

## Additional analyses (reported in the paper)

These are not run by `code/run_analysis.py`. They are notebooks and scripts in `feature_exploration/`, and they read the tables written by step 3 (for example `results/subject_features.csv`), so run steps 1 to 3 first. The notebooks use relative paths (`../data`, `../results`), so start Jupyter from inside `feature_exploration/`.

| File | Purpose |
|---|---|
| `expanded_feature_extraction_55.ipynb` | Builds the expanded feature table (55 candidate features) and writes `results/subject_features_expanded.csv` |
| `expanded_feature_extraction_updated.ipynb` | A later revision of the extraction notebook; writes the same file |
| `consistency_periodicity.ipynb` | Gait consistency score and its diagnostic plots (reads `results/subject_features_expanded.csv`) |
| `waveform_full_corrections.ipynb` | Support-state waveform and contact-quality checks used by the consistency score |
| `LOOCV_RF.py`, `Confounding.py` | Leave-one-out random forest with fold-local median imputation and fold-local covariate adjustment (modes `none`, `without_gait_speed`, `all`) |
| `RF_FT.ipynb`, `RF_Confounded.ipynb` | Random-forest runs on different feature sets, without and with the covariate adjustment |
| `SBFS_RF_LOOCV.ipynb` | Sequential backward floating selection over the expanded features; writes the candidate and history tables and plots |
| `MLP.py`, `LOOCV_MLP.py`, `MLP_FT.ipynb` | Leave-one-out MLP on the expanded features |
| `Feature_Minimization.ipynb` | Small-subset experiments |

## Main findings

- **Assumptions.** Independence and normality fail in every group, controls included. Lag-1 autocorrelation is positive in all groups and lowest in Huntington's. Correlated strides make the variance of 10-stride totals 1.8 to 3.0 times the independence prediction.
- **Group differences.** Stride mean, SD, CV and lag-1 autocorrelation differ across groups (Kruskal-Wallis, BH-corrected). Skew, kurtosis, drift and the variance ratio do not. Stance IQR, swing asymmetry and the gait consistency score also differ across groups.
- **Classification** (leave-one-subject-out): majority baseline 30%, single-feature rule 54%, logistic regression 57%, random forest 59%. An MLP also reaches about 59%, which suggests the features rather than the model are the bottleneck. The added features and the SBFS searches did not improve on the original eight features once seed variation and selection optimism are accounted for.
- **Confounding.** Age, gait speed and gender all differ by group (controls are mostly young women; Parkinson's and ALS are mostly older men), and gait speed tracks stride mean and variability. Stride SD, CV, stance IQR and the consistency score still differ by group after adjusting for every covariate, lag-1 only narrowly, and stride mean does not survive. The covariates alone predict group at 65% accuracy, above the stride features' 58% on the same 60 subjects, and combining them reaches 78%.
- **Accuracy after adjustment.** Removing the covariates' linear effect from the stride features before classifying (60 subjects): raw 58% (logistic regression) / 60% (random forest); all covariates removed 45% / 53%; all except gait speed 53% / 50%. Always guessing the largest group gets 30%.
- **Severity.** Within Huntington's, lower functional capacity (more impairment) goes with higher stride SD and CV and lower lag-1 correlation.

## Authors

Shannon Saad and Derrick Burton, ECE 225A, University of California San Diego.