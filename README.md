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

# 3. run the full analysis (about 3-4 minutes; add --perms 1000 --acc-perms 200 for a quick run); writes everything to results/
python code/run_analysis.py
```

Random seeds are fixed, so rerunning gives the same numbers. See `OUTPUTS_README.md` for options and for what each output means.

## Main findings so far

- **Group differences.** Stride mean, SD, CV and lag-1 autocorrelation differ across groups (Kruskal-Wallis, BH-corrected). Skew, kurtosis, drift and the variance ratio do not.
- **Classification** (leave-one-subject-out, all 63 subjects): majority baseline 30%, single-feature rule 54%, logistic regression 57%, random forest 59%. An MLP also reaches about 59%, which suggests the features rather than the model are the bottleneck. A label-permutation test (1,000 shuffles) puts logistic regression (p = 0.001) and the single-feature rule (p = 0.002) clearly above chance, where shuffled labels score 23% on average.
- **Per class.** Parkinson's is the hardest group: F1 is 0.26–0.28 for logistic regression and the random forest, against 0.56–0.78 for the other groups (`per_class_metrics.csv`).
- **Confounding.** Age, gait speed and gender all differ by group (controls are mostly young women; Parkinson's and ALS are mostly older men), and gait speed tracks stride mean and variability. Stride SD and CV still differ clearly by group after adjusting for every covariate (BH q < 0.001). Lag-1 survives only narrowly (q ≈ 0.04), so treat it as suggestive. Stride mean does not survive adjustment for all covariates together. The covariates alone predict group at 65% accuracy, above the stride features' 58% on the same 60 subjects, and combining them reaches 78%.
- **Two sample sizes.** The main analyses use all 63 subjects. The confound analyses use the 60 with complete metadata (gait speed is missing for als4 and als5, weight for als13), which is why logistic regression scores 57% in one table and 58% in the other.
- **Accuracy after adjustment.** Removing the covariates' linear effect from the stride features before classifying (60 subjects): raw 58% (logistic regression) / 60% (random forest); all covariates removed 45% / 53%; all except gait speed 53% / 50%. Always guessing the largest group gets 30%.
- **Severity.** Within Huntington's, lower functional capacity (more impairment) goes with higher stride SD and CV and lower lag-1 correlation, which suggests these features track the disease itself.
- **Artifact-rule sensitivity.** Rerunning with a stricter cutoff (`--artifact-k 3.5`, 2.4–3.6% of strides flagged instead of 1.2–2.2%) leaves the main conclusions unchanged: the same group differences and pairwise results, SD and CV still significant after full adjustment, and logistic regression still at 57%. Three things weaken. Excess kurtosis falls from medians of 1.1–2.0 to 0.27–0.40 and is no longer significant in ALS, so the heavy tails are partly extreme strides; a tighter cutoff trims tails by construction, so this cannot tell artifacts from real irregular strides. Lag-1 after full adjustment rises to q ≈ 0.08–0.10. Within Huntington's, lag-1 vs severity becomes q = 0.065, while SD and CV stay at q = 0.043.

## Authors

Shannon391, Derrick Burton and inthrip (as in the commit history; edit to full names as you prefer).
