"""
Preprocessing: train/test split, log-target transformation,
and sklearn ColumnTransformer pipeline construction.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils import CAT_FEATURES, NUM_FEATURES, TARGET


def split_features_target(df):
    """
    Separate features (X) and target (y) from the engineered DataFrame.
    Also drops the 'cluster' column if it was added during EDA.

    Parameters
    ----------
    df : engineered DataFrame

    Returns
    -------
    X : pd.DataFrame
    y : pd.Series
    """
    df = df.drop(columns=["cluster"], errors="ignore")
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y


def split_train_test(X, y, test_size = 0.2, random_state = 42):
    """
    Stratify-free train/test split with a fixed random seed.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def log_transform_target(y_train, y_test):
    """
    Apply log transformation to the target to reduce right skew.

    Returns
    -------
    y_train_log, y_test_log : np.ndarray
    """
    return np.log(y_train), np.log(y_test)


def build_preprocessor(
    num_features = NUM_FEATURES,
    cat_features = CAT_FEATURES,
) -> ColumnTransformer:
    """
    Build a ColumnTransformer with:
    - Numerical branch : median imputation → StandardScaler
    - Categorical branch : most-frequent imputation → OneHotEncoder

    Parameters
    ----------
    num_features : list of numerical column names
    cat_features : list of categorical column names

    Returns
    -------
    ColumnTransformer (unfitted)
    """
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_features),
            ("cat", categorical_transformer, cat_features),
        ]
    )
    return preprocessor
