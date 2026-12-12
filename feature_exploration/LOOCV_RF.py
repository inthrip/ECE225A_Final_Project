"""Subject-level leave-one-out evaluation using a Random Forest."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, classification_report, confusion_matrix, roc_auc_score)
from sklearn.ensemble import RandomForestClassifier
from Confounding import prepare_covariates, residualize_fold, ALL_COVARIATES


def LOOCV(selected_features, n_estimators=200, max_depth=None,
          min_samples_split=2, min_samples_leaf=1, max_features='sqrt',
          seed=42, data_path='../results/subject_features_expanded.csv',
          target_column='group', verbose=True, class_weighted=False,
          df=None, subject_column=None, positive_class=None,
          negative_classes=None, n_jobs=-1, adjustment="none",
          metadata=None, **forest_kwargs):
    """Subject-level Random Forest LOOCV with fold-local median imputation.

    Binary mode maps positive_class to 1 and negative_classes to 0;
    None for negative_classes means all remaining classes.
    adjustment: "none", "without_gait_speed", or "all".
    metadata: optional subject metadata CSV path or DataFrame.
    Additional RandomForestClassifier options may be passed as keywords.
    Feature selection and hyperparameter tuning on these results are exploratory.
    """
    df = pd.read_csv(data_path) if df is None else df.copy()
    features = list(selected_features)
    if not features or len(set(features)) != len(features):
        raise ValueError('Select at least one feature; no duplicate features.')
    if subject_column is None:
        subject_column = next((c for c in ('subject', 'subject_id') if c in df), None)
    if subject_column is not None:
        if df[subject_column].isna().any() or not df[subject_column].is_unique:
            raise ValueError('LOOCV requires exactly one row per subject.')
    if target_column in features or (subject_column is not None and subject_column in features):
        raise ValueError('Do not include target or subject ID as a feature.')
    if df[target_column].isna().any():
        raise ValueError('Missing target labels.')
    binary = positive_class is not None
    if not binary and negative_classes is not None:
        raise ValueError('Specify positive_class when using negative_classes.')
    if binary:
        available = set(df[target_column].unique())
        if positive_class not in available:
            raise ValueError(f'Unknown positive class: {positive_class!r}. Available: {available}')
        if negative_classes is None:
            negatives = available - {positive_class}
        elif isinstance(negative_classes, (str, bytes)) or np.isscalar(negative_classes):
            negatives = {negative_classes}
        else:
            negatives = set(negative_classes)
        if not negatives or positive_class in negatives or not negatives <= available:
            raise ValueError(f'Invalid negative classes: {negatives}. Available: {available}')
        df = df.loc[df[target_column].isin(negatives | {positive_class})].copy()
        original_groups = df[target_column].to_numpy(copy=True)
        df[target_column] = (df[target_column] == positive_class).astype(int)
    C, adjusted_columns = prepare_covariates(df, adjustment, metadata, subject_column)
    if C is not None and set(features).intersection(ALL_COVARIATES):
        raise ValueError("Use gait features only when residualizing covariates.")
    X = df[features].apply(pd.to_numeric, errors='raise').to_numpy(dtype=np.float64)
    X[~np.isfinite(X)] = np.nan
    encoder = LabelEncoder()
    y = encoder.fit_transform(df[target_column])
    classes = encoder.classes_
    n_classes = len(classes)
    if n_classes < 2 or np.min(np.bincount(y)) < 2:
        raise ValueError('Each class must contain at least two subjects.')
    predictions, targets, train_accuracies, probabilities, importances = [], [], [], [], []
    for fold, (train_idx, test_idx) in enumerate(LeaveOneOut().split(X)):
        X_train, X_test = X[train_idx].copy(), X[test_idx].copy()
        # Preserve input dimensions even if a feature is entirely missing in training.
        empty = np.isnan(X_train).all(axis=0)
        X_train[:, empty] = 0
        X_test[:, empty] = 0
        imputer = SimpleImputer(strategy='median')
        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)
        if C is not None:
            X_train, X_test = residualize_fold(X_train, X_test, C[train_idx], C[test_idx])
        model = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
            max_features=max_features, random_state=seed, n_jobs=n_jobs,
            class_weight='balanced' if class_weighted else None, **forest_kwargs)
        model.fit(X_train, y[train_idx])
        pred = int(model.predict(X_test)[0])
        probabilities.append(model.predict_proba(X_test)[0])
        train_acc = model.score(X_train, y[train_idx])
        importances.append(model.feature_importances_)
        actual = int(y[test_idx[0]])
        predictions.append(pred)
        targets.append(actual)
        train_accuracies.append(train_acc)
        if verbose:
            print(f'Fold {fold+1}/{len(X)} | Train accuracy: {train_acc:.4f} | Predicted: {classes[pred]} | Actual: {classes[actual]}')
    labels = np.arange(n_classes)
    report = classification_report(targets, predictions, labels=labels, target_names=classes.astype(str), zero_division=0)
    prediction_table = pd.DataFrame({'subject': df[subject_column].to_numpy() if subject_column else df.index.to_numpy(),
                                     'actual': encoder.inverse_transform(targets),
                                     'predicted': encoder.inverse_transform(predictions)})
    prediction_table['correct'] = prediction_table.actual == prediction_table.predicted
    results = dict(accuracy=accuracy_score(targets, predictions),
                   balanced_accuracy=balanced_accuracy_score(targets, predictions),
                   macro_f1=f1_score(targets, predictions, average='macro'),
                   mean_train_accuracy=float(np.mean(train_accuracies)),
                   classification_report=report,
                   confusion_matrix=confusion_matrix(targets, predictions, labels=labels),
                   predictions=np.asarray(predictions), targets=np.asarray(targets),
                   probabilities=np.asarray(probabilities), classes=classes,
                   train_accuracies=np.asarray(train_accuracies),
                   prediction_table=prediction_table, selected_features=features,
                   feature_importances_per_fold=np.asarray(importances),
                   feature_importances=pd.DataFrame({
                       'feature': features,
                       'importance': np.mean(importances, axis=0),
                       'std': np.std(importances, axis=0)
                   }).sort_values('importance', ascending=False).reset_index(drop=True),
                   model_params=model.get_params(),
                   adjustment=adjustment, adjusted_covariates=list(adjusted_columns))
    if binary:
        tn, fp, fn, tp = results['confusion_matrix'].ravel()
        prediction_table['original_group'] = original_groups
        results.update(positive_class=positive_class,
                       negative_classes=sorted(negatives, key=str),
                       sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
                       positive_f1=f1_score(targets, predictions, zero_division=0),
                       roc_auc=roc_auc_score(targets, results['probabilities'][:, 1]))
        if verbose:
            print(f'Positive (1): {positive_class}; Negative (0): {results["negative_classes"]}')
            for metric in ('sensitivity', 'specificity', 'positive_f1', 'roc_auc'):
                print(f'{metric}: {results[metric]:.4f}')
    if verbose:
        for metric in ('accuracy', 'balanced_accuracy', 'macro_f1', 'mean_train_accuracy'):
            print(f'{metric}: {results[metric]:.4f}')
        print(report)
    return results


# Explicit alias for notebooks that also import the MLP LOOCV.
LOOCV_RF = LOOCV


def plot_results(results):
    """Plot pooled confusion matrix and mean impurity-based feature importance."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    ConfusionMatrixDisplay(results['confusion_matrix'], display_labels=results['classes']).plot(cmap='Blues')
    plt.title('Random Forest - LOOCV confusion matrix')
    plt.tight_layout()
    plt.show()
    importance = results['feature_importances'].sort_values('importance')
    plt.figure(figsize=(9, max(4, 0.32 * len(importance))))
    plt.barh(importance['feature'], importance['importance'], xerr=importance['std'], capsize=2)
    plt.xlabel('Mean impurity-based feature importance')
    plt.title('Random Forest - feature importance across folds')
    plt.tight_layout()
    plt.show()

