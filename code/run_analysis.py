"""
ECE 225A project: Can statistical diagnostics of stride timing distinguish
neurodegenerative diseases?   (PhysioNet gait-in-neurodegenerative-disease data)

Run this file; it calls the other modules in order:
  data.py         Part 1  load + artifact flagging
  diagnostics.py  Parts 2, 4  per-subject diagnostics, variance of sums
  stat_tests.py   Part 3  group comparisons, assumption tests
  models.py       Parts 5, 6  classification, confounding
  plotting.py     figures

Usage (from any folder; paths default to the repo's data/ and results/)
  python code/run_analysis.py                          # data/cleaned_data.csv + data/subject_info.csv -> results/
  python code/run_analysis.py --no-meta                # skip the confound analysis
  python code/run_analysis.py --data PATH --meta PATH --out DIR
  python code/run_analysis.py --perms 1000 --acc-perms 200   # quick run (~1 min instead of ~3-4)
  python code/run_analysis.py --artifact-k 3.5 --out DIR     # artifact-rule sensitivity check
  python code/run_analysis.py --demo                   # synthetic data, to test the code

data/subject_info.csv is built by code/make_meta.py.

Input columns required: time, left_stride, right_stride, subject
Metadata CSV (optional): subject, age, height_m, weight_kg, gait_speed (m/s), gender (m/f)
  as covariates, plus duration_severity for the within-group severity check
Requires: numpy pandas scipy scikit-learn matplotlib
"""
import argparse
import warnings
from pathlib import Path

import pandas as pd

from config import FEATURES, GROUP_ORDER
from data import artifact_report, flag_artifacts, load_data, make_demo, subject_group
from diagnostics import subject_table
from models import (accuracy_permutation_test, confound_analysis, evaluate, make_models,
                    per_class_metrics)
from plotting import plot_confusions, plot_features, plot_variance_of_sums
from stat_tests import assumption_failures, group_comparisons

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parent.parent
DEFAULT_DATA = REPO / "data" / "cleaned_data.csv"
DEFAULT_META = REPO / "data" / "subject_info.csv"
DEFAULT_OUT = REPO / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA, help="cleaned gait file (tsv/csv)")
    ap.add_argument("--meta", default=None,
                    help="subject metadata CSV with age, height_m, weight_kg, gait_speed, gender and "
                         "duration_severity (default: data/subject_info.csv if it exists)")
    ap.add_argument("--no-meta", action="store_true", help="skip the confound analysis")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--perms", type=int, default=10000,
                    help="permutations for the group-comparison and chi-square tests")
    ap.add_argument("--acc-perms", type=int, default=1000,
                    help="label permutations for the accuracy-vs-chance test (0 skips it)")
    ap.add_argument("--artifact-k", type=float, default=5.0,
                    help="artifact rule: flag strides more than k robust SDs from the subject's median")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True, parents=True)

    # ---- Part 1
    if a.demo:
        df, meta = make_demo()
        df["group"] = df["subject"].map(subject_group)
    else:
        df = load_data(a.data)
        meta_path = a.meta or (DEFAULT_META if DEFAULT_META.exists() else None)
        if a.no_meta:
            meta_path = None
        elif a.meta is None and meta_path is None:
            print("(data/subject_info.csv not found; run code/make_meta.py to enable the confound check)")
        meta = pd.read_csv(meta_path) if meta_path else None
    df = flag_artifacts(df, k=a.artifact_k)
    rep = artifact_report(df)
    print(f"=== Artifact flagging (k = {a.artifact_k:g} robust SDs) ===\n",
          rep.round(2).to_string(index=False))
    rep.to_csv(out / "artifact_report.csv", index=False)

    # ---- Part 2
    st = subject_table(df)
    st.to_csv(out / "subject_features.csv", index=False)
    print("\n=== Median of diagnostics by group ===")
    print(st.groupby("group")[FEATURES].median().loc[GROUP_ORDER].round(3).to_string())
    plot_features(st, out / "fig_features_by_group.png")

    # ---- Part 3
    kw, pw = group_comparisons(st, FEATURES, a.perms)
    kw.to_csv(out / "kruskal_wallis.csv", index=False)
    pw.to_csv(out / "pairwise_permutation.csv", index=False)
    print("\n=== Kruskal-Wallis across 4 groups (BH-adjusted across features) ===")
    print(kw.round(4).to_string(index=False))
    print("\n=== Pairwise permutation tests, Holm-adjusted (significant only) ===")
    print(pw[pw.p_holm < 0.05].round(4).to_string(index=False) or "none")
    af = assumption_failures(st)
    af.to_csv(out / "assumption_failures.csv", index=False)
    print("\n=== Does each assumption fail within each group? (Wilcoxon vs 0) ===")
    print(af.round(4).to_string(index=False))

    # ---- Part 4
    print("\n=== Variance of sums: observed vs independent prediction (median by group) ===")
    cols = ["pair_var_obs", "pair_var_indep", "pair_var_formula", "pair_ratio",
            "block_var_obs", "block_var_indep", "block_ratio"]
    print(st.groupby("group")[cols].median().loc[GROUP_ORDER].round(5).to_string())
    plot_variance_of_sums(st, out / "fig_variance_of_sums.png")

    # ---- Part 5
    y = st["group"].values
    X = st[FEATURES].values
    models = make_models()
    res, preds = evaluate(models, X, y)
    res.to_csv(out / "model_comparison.csv", index=False)
    print("\n=== Leave-one-person-out results ===")
    print(res.round(3).to_string(index=False))
    print(f"(Huntington majority-class share = {(y == 'Huntington').mean():.3f})")
    pc = per_class_metrics(y, preds)
    pc.to_csv(out / "per_class_metrics.csv", index=False)
    print("\n=== Per-class F1 (leave-one-person-out) ===")
    print(pc.pivot(index="model", columns="class", values="F1")
          .loc[list(preds), GROUP_ORDER].round(3).to_string())
    if a.acc_perms > 0:
        pt = accuracy_permutation_test(models, X, y, a.acc_perms)
        pt.to_csv(out / "accuracy_permutation_test.csv", index=False)
        print("\n=== Is accuracy better than chance? (labels shuffled, LOO refit each time) ===")
        print(pt.round(4).to_string(index=False))
    plot_confusions(y, preds, out / "fig_confusion_matrices.png")
    lr = models["Logistic regression"].fit(X, y)
    coef = pd.DataFrame(lr[-1].coef_.T, index=FEATURES, columns=lr[-1].classes_)
    coef.to_csv(out / "logreg_coefficients.csv")

    # ---- Part 6
    if meta is not None:
        confound_analysis(st, meta, models, y, out, a.perms)
    else:
        print("\n(No metadata file: confound analysis skipped.)")
    print(f"\nAll tables and figures written to {out.resolve()}")

if __name__ == "__main__":
    main()
