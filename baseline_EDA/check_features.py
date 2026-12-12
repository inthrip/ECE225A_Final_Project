"""
Do new per-subject features still separate the groups after adjusting for covariates?

Runs the same confounding checks used for the original 8 stride features
(see run_analysis.py, Part 6) on any table of per-subject features:

  1. Kruskal-Wallis across the 4 groups on each feature, unadjusted
  2. Each covariate vs group, and each covariate vs each feature
     (Spearman for numeric covariates, Mann-Whitney / rank-biserial r for gender)
  3. Kruskal-Wallis after regressing out each covariate alone, then all of them
  4. (optional, --models) leave-one-person-out logistic regression and random forest
     on the raw features vs the covariate-adjusted features

Covariates come from data/subject_info.csv (built by make_meta.py): age, height_m,
weight_kg, gait_speed and gender (coded male = 1). Missing covariate values are
excluded per test, never imputed; every row reports the n it used.

Input: a CSV with a 'subject' column (e.g. als1, control3, hunt12, park7) and one row
per subject. Every other numeric column is treated as a feature unless --features is given.

Usage (from the repo root):
  python code/check_features.py partner_features.csv
  python code/check_features.py partner_features.csv --features swing_cv dfa_alpha
  python code/check_features.py partner_features.csv --include-original --models
  python code/check_features.py partner_features.csv --out results/partner_check

Outputs (in --out, default results/feature_check/):
  feature_summary.csv            one row per feature: raw vs fully adjusted p/q and a verdict
  feature_adjusted_kw.csv        p before/after adjustment, for every covariate and 'all'
  feature_covariate_assoc.csv    covariate vs group and covariate vs feature tests
  feature_residualized_models.csv  (only with --models)
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from config import FEATURES, GROUP_ORDER
from data import subject_group
from models import (adjusted_kw, covariate_associations, prepare_covariates,
                    residualized_models_table)
from stat_tests import multipletests

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parent.parent
DEFAULT_META = REPO / "data" / "subject_info.csv"
DEFAULT_ORIGINAL = REPO / "results" / "subject_features.csv"
DEFAULT_OUT = REPO / "results" / "feature_check"
ALPHA = 0.05


def load_features(path, wanted=None):
    df = pd.read_csv(path, sep=None, engine="python")      # comma or tab
    df.columns = [c.strip() for c in df.columns]
    if "subject" not in df:
        raise SystemExit(f"{path} needs a 'subject' column (e.g. als1, control3).")
    df["subject"] = df["subject"].astype(str).str.strip()
    dup = df["subject"][df["subject"].duplicated()].unique()
    if len(dup):
        raise SystemExit(f"Expected one row per subject; duplicated: {list(dup)[:10]}. "
                         "Average left/right foot (or other repeats) to one value per subject first.")
    if wanted:
        missing = [f for f in wanted if f not in df]
        if missing:
            raise SystemExit(f"Columns not found in {path}: {missing}")
        feats = list(wanted)
    else:
        skip = {"subject", "group"}
        feats = [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]
        ignored = [c for c in df.columns if c not in skip and c not in feats]
        if ignored:
            print(f"Ignoring non-numeric columns: {ignored}")
    if not feats:
        raise SystemExit("No numeric feature columns found.")
    df = df[["subject"] + feats].copy()
    for f in feats:
        df[f] = pd.to_numeric(df[f], errors="coerce")
    df["group"] = df["subject"].map(subject_group)
    return df, feats


def outlier_report(d, feats, k=5.0):
    """Subjects more than k robust SDs (1.4826 x MAD) from a feature's median.
    A few extreme values can dominate the linear adjustment and distort the adjusted p."""
    rows = []
    for f in feats:
        x = d[f]
        med = x.median()
        mad = 1.4826 * (x - med).abs().median()
        if not mad or np.isnan(mad):
            continue
        z = (x - med) / mad
        bad = d.loc[z.abs() > k, "subject"].tolist()
        if bad:
            rows.append((f, bad, z.abs().max()))
    return rows


def raw_kw(d, feats):
    rows = []
    for f in feats:
        s = d.dropna(subset=[f])
        h, p = stats.kruskal(*[s.loc[s.group == g, f] for g in GROUP_ORDER])
        rows.append({"feature": f, "n": len(s), "H": h, "p_kw": p})
    out = pd.DataFrame(rows)
    out["q_bh"] = multipletests(out["p_kw"], method="fdr_bh")[1]
    return out


def verdict(q_raw, q_adj):
    if q_raw >= ALPHA:
        return "no group difference to begin with"
    if q_adj < ALPHA:
        return "holds up"
    return "does not hold up"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("features_csv", help="per-subject feature table with a 'subject' column")
    ap.add_argument("--features", nargs="+", help="columns to test (default: all numeric columns)")
    ap.add_argument("--meta", default=DEFAULT_META, help="covariate table (default data/subject_info.csv)")
    ap.add_argument("--include-original", action="store_true",
                    help="also test the original 8 features from results/subject_features.csv, for comparison")
    ap.add_argument("--models", action="store_true",
                    help="also run leave-one-person-out classifiers on raw vs adjusted features (slower)")
    ap.add_argument("--perms", type=int, default=10000, help="permutations for the gender test")
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    df, feats = load_features(a.features_csv, a.features)
    if a.include_original:
        orig = pd.read_csv(DEFAULT_ORIGINAL)[["subject"] + FEATURES]
        clash = [f for f in FEATURES if f in feats]
        orig = orig.rename(columns={f: f + "_original" for f in clash})
        df = df.merge(orig, on="subject", how="left")
        feats = feats + [f + "_original" if f in clash else f for f in FEATURES]

    cov, covs = prepare_covariates(pd.read_csv(a.meta))
    unmatched = sorted(set(df["subject"]) - set(cov["subject"]))
    if unmatched:
        print(f"Warning: no metadata for {unmatched}; they are left out of adjusted tests.")
    d = df.merge(cov, on="subject", how="left")
    print(f"{len(d)} subjects, {len(feats)} features, covariates: {covs}")
    print("Subjects per group:", d.group.value_counts().reindex(GROUP_ORDER).to_dict())

    flagged = outlier_report(d, feats)
    if flagged:
        print("\nWARNING: extreme subjects (> 5 robust SDs from the median) can dominate the linear")
        print("adjustment and make an adjusted result unreliable. Check for unremoved artifact strides,")
        print("or log-transform skewed features, before trusting these rows:")
        for f, subs, zmax in flagged:
            print(f"  {f}: {subs} (largest {zmax:.0f} robust SDs)")

    # 1. unadjusted group differences
    kw = raw_kw(d, feats)

    # 2. covariate associations
    assoc = covariate_associations(d, covs, a.perms, features=feats)
    assoc.to_csv(out / "feature_covariate_assoc.csv", index=False)

    # 3. adjusted Kruskal-Wallis; BH across features within each adjustment
    adj = adjusted_kw(d, covs, features=feats)
    adj["q_bh_adjusted"] = adj.groupby("adjusted_for")["p_kw_adjusted"].transform(
        lambda p: multipletests(p, method="fdr_bh")[1])
    adj.to_csv(out / "feature_adjusted_kw.csv", index=False)

    # summary: raw (all subjects) vs adjusted for every covariate (complete-case subjects)
    full = adj[adj.adjusted_for == "all"].set_index("feature")
    summ = kw.set_index("feature")[["n", "p_kw", "q_bh"]].rename(
        columns={"n": "n_raw", "p_kw": "p_raw", "q_bh": "q_raw"})
    summ["n_adjusted"] = full["n"]
    summ["p_adjusted_all"] = full["p_kw_adjusted"]
    summ["q_adjusted_all"] = full["q_bh_adjusted"]
    single = adj[adj.adjusted_for.isin(covs)].pivot(index="feature", columns="adjusted_for",
                                                   values="q_bh_adjusted")
    for lab in adj.adjusted_for.unique():
        if lab.startswith("all_except_"):
            part = adj[adj.adjusted_for == lab].set_index("feature")
            summ["q_" + lab] = part["q_bh_adjusted"]
            summ["verdict_" + lab] = [verdict(qr, qa) for qr, qa in zip(summ.q_raw, summ["q_" + lab])]
    summ["worst_single_covariate"] = single.idxmax(axis=1)
    summ["q_worst_single"] = single.max(axis=1)
    summ["verdict"] = [verdict(r.q_raw, r.q_adjusted_all) for r in summ.itertuples()]
    summ["extreme_subjects"] = [", ".join(dict((f, s) for f, s, _ in flagged).get(f, []))
                                for f in summ.index]
    summ = summ.loc[feats].reset_index()
    summ.to_csv(out / "feature_summary.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n=== Does each feature still separate the groups after adjusting for every covariate? ===")
    print(summ.round(4).to_string(index=False))
    print(f"\n'holds up' = q_raw < {ALPHA} and q_adjusted_all < {ALPHA} (Benjamini-Hochberg across features).")
    print("Adjusting for gait speed may also remove real disease effect, so 'all' is a worst case.")

    print("\nCovariates that differ by group:")
    g = assoc[assoc.test.str.contains("across groups")]
    print(g.round(4).to_string(index=False))
    links = assoc[~assoc.test.str.contains("across groups") & (assoc.q_bh < ALPHA)]
    print("\nCovariate-feature associations with q_bh < 0.05:")
    print(links.round(4).to_string(index=False) if len(links) else "none")

    # 4. optional classifiers
    if a.models:
        res = residualized_models_table(d, covs, features=feats)
        res.to_csv(out / "feature_residualized_models.csv", index=False)
        print("\n=== Leave-one-person-out accuracy, raw vs covariate-adjusted features ===")
        print(res.pivot(index="adjusted_for", columns="model", values="accuracy")
              .loc[res.adjusted_for.unique()].round(3).to_string())

    print(f"\nWritten to {out.resolve()}")


if __name__ == "__main__":
    main()
