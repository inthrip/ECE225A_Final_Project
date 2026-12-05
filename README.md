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
| `results/` | All tables and figures written by the pipeline |
| `OUTPUTS_README.md` | Column-by-column guide to every file in `results/` |

## Reproducing the results

Requires Python 3 with numpy, pandas, scipy, scikit-learn and matplotlib (plus jupyter for the notebooks, and torch for `MLP_ref.ipynb`). Run from the repository root:

```bash
# 1. (optional) rebuild data/cleaned_data.csv from the raw files
jupyter nbconvert --to notebook --execute --inplace data_cleaning.ipynb

# 2. build the subject metadata used by the confound check
python code/make_meta.py

# 3. run the full analysis (about 1 minute); writes everything to results/
python code/run_analysis.py
```

Random seeds are fixed, so rerunning gives the same numbers. See `OUTPUTS_README.md` for options and for what each output means.

## Main findings so far

- **Group differences.** Stride mean, SD, CV and lag-1 autocorrelation differ across groups (Kruskal-Wallis, BH-corrected). Skew, kurtosis, drift and the variance ratio do not.
- **Classification** (leave-one-subject-out): majority baseline 30%, single-feature rule 54%, logistic regression 57%, random forest 59%. An MLP also reaches about 59%, which suggests the features rather than the model are the bottleneck.
- **Confounding.** Age, gait speed and gender all differ by group (controls are mostly young women; Parkinson's and ALS are mostly older men), and gait speed tracks stride mean and variability. Stride SD, CV and lag-1 still differ by group after adjusting for every covariate, but stride mean does not survive adjustment for all of them together. The covariates alone predict group at 65% accuracy, above the stride features' 58% on the same 60 subjects, and combining them reaches 78%.
- **Accuracy after adjustment.** Removing the covariates' linear effect from the stride features before classifying (60 subjects): raw 58% (logistic regression) / 60% (random forest); all covariates removed 45% / 53%; all except gait speed 53% / 50%. Always guessing the largest group gets 30%.
- **Severity.** Within Huntington's, lower functional capacity (more impairment) goes with higher stride SD and CV and lower lag-1 correlation, which suggests these features track the disease itself.

## Authors

Shannon391, Derrick Burton and inthrip (as in the commit history; edit to full names as you prefer).
