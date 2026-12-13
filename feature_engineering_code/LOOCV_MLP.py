"""Subject-level leave-one-out evaluation using the MLP in MLP.py."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.impute import SimpleImputer
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, classification_report, confusion_matrix, roc_auc_score)
from MLP import MLP


def LOOCV(selected_features, model_dimensions_arr, epochs=150,
          learning_rate=0.001, weight_decay=0.1, seed=42,
          data_path='../results/subject_features_expanded.csv',
          target_column='group', device=None, verbose=True,
          class_weighted=False, df=None, subject_column=None,
          positive_class=None, negative_classes=None):
    """Run full-batch Adam LOOCV and return metrics, predictions and losses.

    Supply full model dimensions, e.g. [len(selected_features), 64, 64, 4].
    Pass df directly or load data_path. Each row must be one unique subject.
    If subject_column is supplied (or subject/subject_id exists), verify uniqueness.
    Feature selection must be fixed independently of held-out labels for an
    unbiased evaluation; tuning on these results is exploratory.
    Binary mode: positive_class is an original label; negative_classes is a
    label or collection of labels. None means all other classes. Unselected
    groups are excluded. Binary labels are 0 (negative) and 1 (positive).
    """
    df = pd.read_csv(data_path) if df is None else df.copy()
    features = list(selected_features)
    dims = list(model_dimensions_arr)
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
    X = df[features].apply(pd.to_numeric, errors='raise').to_numpy(dtype=np.float64)
    X[~np.isfinite(X)] = np.nan
    encoder = LabelEncoder()
    y = encoder.fit_transform(df[target_column])
    classes = encoder.classes_
    n_classes = len(classes)
    if n_classes < 2 or np.min(np.bincount(y)) < 2:
        raise ValueError('Each class must contain at least two subjects.')
    if (len(dims) < 2 or any(not isinstance(d, (int, np.integer)) or d <= 0 for d in dims)
            or dims[0] != len(features) or dims[-1] != n_classes):
        raise ValueError(f'Model dimensions must start with {len(features)} and end with {n_classes}, with positive integer widths.')
    if not isinstance(epochs, (int, np.integer)) or epochs < 1:
        raise ValueError('epochs must be a positive integer.')
    if not np.isfinite(learning_rate) or learning_rate <= 0 or not np.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError('Invalid learning rate or weight decay.')
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    predictions, targets, loss_history, train_accuracies, probabilities = [], [], [], [], []
    for fold, (train_idx, test_idx) in enumerate(LeaveOneOut().split(X)):
        X_train, X_test = X[train_idx].copy(), X[test_idx].copy()
        # Preserve input dimensions even if a feature is entirely missing in training.
        empty = np.isnan(X_train).all(axis=0)
        X_train[:, empty] = 0
        X_test[:, empty] = 0
        imputer = SimpleImputer(strategy='median')
        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)
        scaler = StandardScaler()
        X_train = torch.tensor(scaler.fit_transform(X_train), dtype=torch.float32, device=device)
        X_test = torch.tensor(scaler.transform(X_test), dtype=torch.float32, device=device)
        y_train = torch.tensor(y[train_idx], dtype=torch.long, device=device)
        torch.manual_seed(seed)
        model = MLP(dims).to(device)
        weights = None
        if class_weighted:
            counts = np.bincount(y[train_idx], minlength=n_classes)
            weights = torch.tensor(len(train_idx)/(n_classes*counts), dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        model.train()
        fold_losses = []
        for _ in range(epochs):
            optimizer.zero_grad()
            loss = criterion(model(X_train), y_train)
            loss.backward()
            optimizer.step()
            fold_losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            logits = model(X_test)
            pred = logits.argmax(dim=1).item()
            probabilities.append(logits.softmax(dim=1).cpu().numpy()[0])
            train_acc = (model(X_train).argmax(dim=1) == y_train).float().mean().item()
        actual = int(y[test_idx[0]])
        predictions.append(pred)
        targets.append(actual)
        loss_history.append(fold_losses)
        train_accuracies.append(train_acc)
        if verbose:
            print(f'Fold {fold+1}/{len(X)} | Loss: {fold_losses[-1]:.4f} | Predicted: {classes[pred]} | Actual: {classes[actual]}')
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
                   loss_history=np.asarray(loss_history), train_accuracies=np.asarray(train_accuracies),
                   prediction_table=prediction_table, selected_features=features,
                   model_dimensions=dims)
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


def plot_results(results):
    """Plot the pooled confusion matrix and mean training loss across folds."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    ConfusionMatrixDisplay(results['confusion_matrix'], display_labels=results['classes']).plot(cmap='Blues')
    plt.title('MLP - LOOCV confusion matrix')
    plt.tight_layout()
    plt.show()
    losses = results['loss_history']
    plt.figure()
    plt.plot(np.arange(1, losses.shape[1]+1), losses.mean(axis=0))
    plt.xlabel('Epoch')
    plt.ylabel('Mean training loss')
    plt.title('Training loss across LOOCV folds')
    plt.tight_layout()
    plt.show()
