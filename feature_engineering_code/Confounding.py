"""Fold-local linear adjustment of subject-level gait features."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression

DEMOGRAPHICS = ('age', 'gender', 'height_m', 'weight_kg')
ALL_COVARIATES = DEMOGRAPHICS + ('gait_speed',)
MODES = {'none': (), 'without_gait_speed': DEMOGRAPHICS, 'all': ALL_COVARIATES}


def prepare_covariates(df, mode='none', metadata=None, subject_column=None):
    """Return covariate matrix in exactly the input subject order and column names.

    metadata can be a DataFrame or CSV path; only missing covariate columns
    are merged, by subject ID. No statistical fitting occurs here.
    """
    if mode not in MODES:
        raise ValueError(f'Unknown adjustment mode {mode!r}; choose {list(MODES)}')
    columns = MODES[mode]
    if not columns:
        return None, columns
    missing = [c for c in columns if c not in df]
    data = df.copy()
    if missing:
        if metadata is None or subject_column is None:
            raise ValueError(f'Missing covariates {missing}; supply metadata and subject IDs.')
        meta = metadata.copy() if isinstance(metadata, pd.DataFrame) else pd.read_csv(metadata)
        key = subject_column if subject_column in meta else next((c for c in ('subject', 'subject_id') if c in meta), None)
        if key is None or meta[key].isna().any() or not meta[key].is_unique:
            raise ValueError('Metadata must have unique, nonmissing subject IDs.')
        if not set(missing).issubset(meta.columns):
            raise ValueError(f'Metadata lacks columns: {set(missing) - set(meta.columns)}')
        if not data[subject_column].isin(meta[key]).all():
            raise ValueError('Some feature subjects have no matching metadata record.')
        data = data.merge(meta[[key, *missing]].rename(columns={key: subject_column}),
                          on=subject_column, how='left', sort=False, validate='one_to_one')
    cov = data[list(columns)].copy()
    gender = cov['gender'].astype('string').str.strip().str.lower()
    encoded = gender.map({'m': 1, 'male': 1, 'f': 0, 'female': 0, '1': 1, '0': 0, '1.0': 1, '0.0': 0})
    if (gender.notna() & encoded.isna()).any():
        raise ValueError('Unrecognized gender encoding; use m/f, male/female, or 1/0.')
    cov['gender'] = encoded
    C = cov.apply(pd.to_numeric, errors='raise').to_numpy(dtype=float, na_value=np.nan)
    C[~np.isfinite(C)] = np.nan
    return C, columns


def residualize_fold(X_train, X_test, C_train, C_test):
    """Fit covariate imputation and regression on training subjects only."""
    C_train, C_test = C_train.copy(), C_test.copy()
    # A covariate entirely missing in training cannot be estimated.
    keep = ~np.isnan(C_train).all(axis=0)
    if not keep.any():
        raise ValueError('No observed adjustment covariates in this training fold.')
    C_train, C_test = C_train[:, keep], C_test[:, keep]
    imputer = SimpleImputer(strategy='most_frequent')
    # Median for continuous covariates; mode for binary gender (column 1).
    medians = np.nanmedian(C_train, axis=0)
    if keep[1]:
        gender_index = int(keep[:1].sum())
        medians[gender_index] = imputer.fit(C_train[:, [gender_index]]).statistics_[0]
    C_train = np.where(np.isnan(C_train), medians, C_train)
    C_test = np.where(np.isnan(C_test), medians, C_test)
    regression = LinearRegression().fit(C_train, X_train)
    return X_train - regression.predict(C_train), X_test - regression.predict(C_test)