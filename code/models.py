"""Parts 5 and 6: classifiers, leave-one-person-out evaluation, confounding analysis."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import LeaveOneOut, cross_val_predict, permutation_test_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from config import (BINARY_COVARIATES, DISEASE_AFFECTED_COVARIATES, FEATURES, GROUP_ORDER,
                    NUMERIC_COVARIATES, RNG,
                    SEVERITY_COLUMN, SEVERITY_SCALES)
from stat_tests import multipletests


class SingleFeatureRule(BaseEstimator, ClassifierMixin):
    """Picks (inside each training fold) the one feature whose depth-2 tree fits best."""
    def __init__(self, max_depth=2):
        self.max_depth = max_depth

    def fit(self, X, y):
        X = np.asarray(X)
        best = -1
        for j in range(X.shape[1]):
            t = DecisionTreeClassifier(max_depth=self.max_depth, random_state=0).fit(X[:, [j]], y)
            acc = t.score(X[:, [j]], y)
            if acc > best:
                best, self.j_, self.tree_ = acc, j, t
        self.classes_ = self.tree_.classes_
        return self

    def predict(self, X):
        return self.tree_.predict(np.asarray(X)[:, [self.j_]])


def make_models():
    imp = lambda: SimpleImputer(strategy="median")
    return {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Single-feature rule": make_pipeline(imp(), SingleFeatureRule()),
        "Logistic regression": make_pipeline(imp(), StandardScaler(),
                                             LogisticRegression(C=1.0, max_iter=5000)),
        "Random forest": make_pipeline(imp(), RandomForestClassifier(
            n_estimators=500, min_samples_leaf=2, random_state=0)),
    }


def bootstrap_ci(y, pred, metric, n=2000):
    vals = []
    for _ in range(n):
        idx = RNG.integers(0, len(y), len(y))
        vals.append(metric(y[idx], pred[idx]))
    return np.percentile(vals, [2.5, 97.5])


def evaluate(models, X, y):
    rows, preds = [], {}
    for name, m in models.items():
        p = cross_val_predict(m, X, y, cv=LeaveOneOut())
        preds[name] = p
        acc = lambda a, b: (a == b).mean()
        bal = balanced_accuracy_score
        f1 = lambda a, b: f1_score(a, b, average="macro")
        row = {"model": name}
        for label, fn in [("accuracy", acc), ("balanced_acc", bal), ("macro_F1", f1)]:
            lo, hi = bootstrap_ci(y, p, fn)
            row[label] = fn(y, p)
            row[label + "_95CI"] = f"[{lo:.2f}, {hi:.2f}]"
        rows.append(row)
    return pd.DataFrame(rows), preds


def per_class_metrics(y, preds):
    """Precision, recall and F1 for each class, from the leave-one-person-out predictions."""
    rows = []
    for name, p in preds.items():
        prec, rec, f1, n = precision_recall_fscore_support(y, p, labels=GROUP_ORDER, zero_division=0)
        for g, a, b, c, k in zip(GROUP_ORDER, prec, rec, f1, n):
            rows.append({"model": name, "class": g, "n": int(k),
                         "precision": a, "recall": b, "F1": c})
    return pd.DataFrame(rows)


# Too slow for the random forest (about 10 s per leave-one-out run, so hours for 1000 permutations).
PERMUTATION_TEST_MODELS = ["Single-feature rule", "Logistic regression"]


def accuracy_permutation_test(models, X, y, n_perm=1000, seed=2250):
    """Is leave-one-person-out accuracy better than chance?  The group labels are shuffled
    n_perm times and the whole leave-one-out evaluation is redone each time; p is the share of
    shuffles scoring at least the observed accuracy.  Uses its own seeded generator so the
    shared RNG (and therefore every other reported number) is unaffected."""
    rows = []
    for name in PERMUTATION_TEST_MODELS:
        acc, null, p = permutation_test_score(models[name], X, y, cv=LeaveOneOut(),
                                              n_permutations=n_perm, scoring="accuracy",
                                              random_state=seed, n_jobs=-1)
        rows.append({"model": name, "accuracy": acc, "null_mean": null.mean(),
                     "null_95th_pct": np.percentile(null, 95), "n_perm": n_perm, "p_perm": p})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Part 6: confounding
#
# Missing metadata is handled by exclusion, never imputation: each analysis uses the
# subjects that have every covariate it needs, and reports that n.  Imputing a pooled
# mean/median would pull those subjects toward the other groups (covariates differ by
# group), and imputing a group-specific value would use the label being tested.

def prepare_covariates(meta):
    """Numeric covariates as-is, binary ones coded 0/1. Returns (table, covariate names)."""
    out = meta[["subject"]].copy()
    covs = []
    for c in NUMERIC_COVARIATES:
        if c in meta:
            out[c] = pd.to_numeric(meta[c], errors="coerce")
            covs.append(c)
    for c, (name, one) in BINARY_COVARIATES.items():
        if c in meta:
            v = meta[c].astype("string").str.strip().str.lower()
            out[name] = np.where(v.isna(), np.nan, (v == one).astype(float))
            covs.append(name)
    covs = [c for c in covs if out[c].notna().sum() > 10]
    return out, covs


def perm_chi2(groups, values, n_perm=10000):
    """Chi-square test of group x binary covariate with a permutation p-value (small cells)."""
    gi = pd.factorize(np.asarray(groups))[0]
    v = np.asarray(values).astype(int)
    k = gi.max() + 1

    def chi2(vals):
        tab = np.zeros((k, 2))
        np.add.at(tab, (gi, vals), 1)
        exp = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / tab.sum()
        return ((tab - exp) ** 2 / exp).sum()

    obs = chi2(v)
    cnt = 0
    for _ in range(n_perm):
        RNG.shuffle(v)
        cnt += chi2(v) >= obs - 1e-12
    return obs, (cnt + 1) / (n_perm + 1)


def covariate_associations(d, covs, n_perm=10000, features=FEATURES):
    """(a) Does each covariate differ by group, and does it track each stride feature?"""
    group_rows, feat_rows = [], []
    for c in covs:
        sub = d.dropna(subset=[c])
        binary = set(sub[c].unique()) <= {0.0, 1.0}
        if binary:
            h, p = perm_chi2(sub["group"].values, sub[c].values, n_perm)
            test = "chi-square across groups (permutation p)"
        else:
            h, p = stats.kruskal(*[sub.loc[sub.group == g, c] for g in GROUP_ORDER])
            test = "KW across groups"
        group_rows.append({"covariate": c, "test": test, "stat": h, "p": p, "n": len(sub)})
        for f in features:
            s2 = sub.dropna(subset=[f])
            if binary:
                a, b = s2.loc[s2[c] == 1, f], s2.loc[s2[c] == 0, f]
                u, p = stats.mannwhitneyu(a, b)
                r = 2 * u / (len(a) * len(b)) - 1        # rank-biserial: > 0 means higher when c = 1
                test = f"Mann-Whitney (rank-biserial r) with {f}"
            else:
                r, p = stats.spearmanr(s2[c], s2[f])
                test = f"Spearman with {f}"
            feat_rows.append({"covariate": c, "test": test, "stat": r, "p": p, "n": len(s2)})
    g, f = pd.DataFrame(group_rows), pd.DataFrame(feat_rows)
    g["q_bh"] = multipletests(g["p"], method="fdr_bh")[1]      # BH within each family of tests
    f["q_bh"] = multipletests(f["p"], method="fdr_bh")[1]
    return pd.concat([g, f], ignore_index=True)


def adjustment_sets(covs):
    """(label, covariates) pairs: each covariate alone, all of them, and all except the
    disease-affected ones (e.g. gait speed), when that differs from 'all'."""
    sets = [(c, [c]) for c in covs] + [("all", list(covs))]
    keep = [c for c in covs if c not in DISEASE_AFFECTED_COVARIATES]
    if len(keep) > 1 and len(keep) < len(covs):
        drop = [c for c in covs if c in DISEASE_AFFECTED_COVARIATES]
        sets.append(("all_except_" + "_".join(drop), keep))
    return sets


def adjusted_kw(d, covs, features=FEATURES):
    """(b) Kruskal-Wallis on each feature before vs after regressing out covariates.
    Done for each covariate alone and for all of them together; raw and adjusted p use the same subjects."""
    rows = []
    for label, adj in adjustment_sets(covs):
        sub = d.dropna(subset=adj)
        Z = np.column_stack([np.ones(len(sub))] + [sub[c].values for c in adj])
        for f in features:
            s2 = sub.dropna(subset=[f])
            Zf = Z[sub[f].notna().values]
            beta, *_ = np.linalg.lstsq(Zf, s2[f].values, rcond=None)
            resid = s2[f].values - Zf @ beta
            p0 = stats.kruskal(*[s2.loc[s2.group == g, f] for g in GROUP_ORDER]).pvalue
            p1 = stats.kruskal(*[resid[(s2.group == g).values] for g in GROUP_ORDER]).pvalue
            rows.append({"feature": f, "adjusted_for": label,
                         "n": len(s2), "p_kw_raw": p0, "p_kw_adjusted": p1})
    out = pd.DataFrame(rows)
    # BH across the features within each adjustment set (same convention as kruskal_wallis.csv
    # and check_features.py)
    out["q_bh_adjusted"] = out.groupby("adjusted_for")["p_kw_adjusted"].transform(
        lambda p: multipletests(p, method="fdr_bh")[1])
    return out


def confound_models_table(d, covs, models):
    """(c) Leave-one-person-out logistic regression with and without covariates.
    All rows use the same subjects (complete on every covariate) so they are comparable."""
    sub = d.dropna(subset=covs).reset_index(drop=True)
    yd = sub["group"].values
    lr = models["Logistic regression"]
    inputs = ([(f"{c} only", [c]) for c in covs] + [("All covariates only", covs),
              ("Stride features", FEATURES)] +
              [(f"Stride features + {c}", FEATURES + [c]) for c in covs] +
              [("Stride features + all covariates", FEATURES + covs)])
    res = []
    for label, cols in inputs:
        p = cross_val_predict(lr, sub[cols].values, yd, cv=LeaveOneOut())
        res.append({"inputs (logistic reg.)": label, "n": len(sub),
                    "accuracy": (p == yd).mean(),
                    "balanced_acc": balanced_accuracy_score(yd, p)})
    return pd.DataFrame(res)


class Residualize(BaseEstimator, TransformerMixin):
    """Removes the linear effect of covariates from features inside a pipeline.
    Input columns: the n_features feature columns first, then the covariate columns.
    The regression is fit on the training fold only, so held-out subjects never inform it."""
    def __init__(self, n_features):
        self.n_features = n_features

    def _split(self, X):
        X = np.asarray(X, float)
        Z = np.column_stack([np.ones(len(X)), X[:, self.n_features:]])
        return X[:, :self.n_features], Z

    def fit(self, X, y=None):
        F, Z = self._split(X)
        self.beta_ = np.linalg.lstsq(Z, F, rcond=None)[0]
        return self

    def transform(self, X):
        F, Z = self._split(X)
        return F - Z @ self.beta_


def residualized_models_table(d, covs, features=FEATURES):
    """Leave-one-person-out accuracy on raw features vs features with covariates regressed out
    (each covariate alone, then all). Same subjects (complete on every covariate) in every row."""
    sub = d.dropna(subset=covs).reset_index(drop=True)
    yd = sub["group"].values
    clfs = {"Logistic regression": lambda: LogisticRegression(C=1.0, max_iter=5000),
            "Random forest": lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                                            random_state=0)}
    rows = []
    for label, adj in [("none", [])] + adjustment_sets(covs):
        X = sub[features + adj].values
        for name, clf in clfs.items():
            steps = [SimpleImputer(strategy="median")]
            steps += [Residualize(len(features))] if adj else []
            steps += [StandardScaler(), clf()]
            p = cross_val_predict(make_pipeline(*steps), X, yd, cv=LeaveOneOut())
            rows.append({"adjusted_for": label, "model": name, "n": len(sub),
                         "accuracy": (p == yd).mean(),
                         "balanced_acc": balanced_accuracy_score(yd, p)})
    return pd.DataFrame(rows)


def severity_within_group(st, meta):
    """Disease duration/severity vs each feature, separately within each disease group."""
    if SEVERITY_COLUMN not in meta:
        return None
    d = st.merge(meta[["subject", SEVERITY_COLUMN]], on="subject", how="left")
    rows = []
    for g, scale in SEVERITY_SCALES.items():
        sub = d[(d.group == g)].dropna(subset=[SEVERITY_COLUMN])
        for f in FEATURES:
            s2 = sub.dropna(subset=[f])
            r, p = stats.spearmanr(s2[SEVERITY_COLUMN], s2[f])
            rows.append({"group": g, "severity_scale": scale, "feature": f,
                         "n": len(s2), "spearman_r": r, "p": p})
    out = pd.DataFrame(rows)
    out["q_bh"] = multipletests(out["p"], method="fdr_bh")[1]
    return out


def confound_analysis(st, meta, models, y, outdir, n_perm=10000):
    cov_table, covs = prepare_covariates(meta)
    if not covs:
        print("No usable covariate columns in metadata; skipping confound analysis.")
        return
    d = st.merge(cov_table, on="subject", how="left")
    n_missing = {c: int(d[c].isna().sum()) for c in covs if d[c].isna().any()}
    print(f"\nCovariates checked: {covs}")
    print(f"Subjects excluded per covariate for missing values: {n_missing or 'none'}")

    assoc = covariate_associations(d, covs, n_perm)
    assoc.to_csv(outdir / "confound_associations.csv", index=False)
    print("\nCovariate vs group, and covariate vs feature (q_bh significant shown):")
    print(assoc[assoc.test.str.contains("across groups") | (assoc.q_bh < 0.05)]
          .round(4).to_string(index=False))

    adj = adjusted_kw(d, covs)
    adj.to_csv(outdir / "confound_adjusted_kw.csv", index=False)
    print("\nKruskal-Wallis p after removing the linear effect of each covariate (columns):")
    print(adj.pivot(index="feature", columns="adjusted_for", values="p_kw_adjusted")
          .loc[FEATURES, [lab for lab, _ in adjustment_sets(covs)]].round(4).to_string())

    res = confound_models_table(d, covs, models)
    res.to_csv(outdir / "confound_models.csv", index=False)
    print("\nDoes adding covariates change performance?")
    print(res.round(3).to_string(index=False))

    resid = residualized_models_table(d, covs)
    resid.to_csv(outdir / "confound_residualized_models.csv", index=False)
    print("\nAccuracy with covariates regressed out of the stride features (same subjects):")
    print(resid.pivot(index="adjusted_for", columns="model", values="accuracy")
          .loc[["none"] + [lab for lab, _ in adjustment_sets(covs)]].round(3).to_string())

    sev = severity_within_group(st, meta)
    if sev is not None:
        sev.to_csv(outdir / "severity_within_group.csv", index=False)
        print("\nDisease duration/severity vs features within each disease group (q_bh < 0.1 shown):")
        print(sev[sev.q_bh < 0.1].round(4).to_string(index=False) or "none")
