"""
Unit tests for src/preprocessing.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from preprocessing import (
    split_features_target,
    split_train_test,
    log_transform_target,
    build_preprocessor,
)
from utils import NUM_FEATURES, CAT_FEATURES, TARGET


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

@pytest.fixture
def engineered_df():
    """
    Minimal engineered DataFrame (post feature_engineering).
    Contains all expected columns with plausible values.
    """
    n = 100
    rng = np.random.default_rng(42)
    data = {
        "price": rng.integers(200_000, 1_000_000, n).astype(float),
        "bedrooms": rng.integers(1, 6, n),
        "bathrooms": rng.choice([1.0, 1.5, 2.0, 2.5, 3.0], n),
        "sqft_living": rng.integers(800, 4000, n),
        "sqft_lot": rng.integers(2000, 20000, n),
        "floors": rng.choice([1.0, 1.5, 2.0], n),
        "condition": rng.integers(1, 6, n),
        "grade": rng.integers(4, 12, n),
        "sqft_above": rng.integers(800, 3000, n),
        "sqft_basement": rng.integers(0, 1000, n),
        "lat": rng.uniform(47.1, 47.8, n),
        "long": rng.uniform(-122.5, -121.3, n),
        "house_age": rng.integers(0, 80, n),
        "years_since_renovation": np.where(rng.random(n) > 0.7, rng.integers(1, 40, n).astype(float), np.nan),
        "waterfront": rng.integers(0, 2, n),
        "view": rng.integers(0, 5, n),
        "zipcode": rng.choice([98001, 98002, 98003], n),
        "is_renovated": rng.integers(0, 2, n),
        "month_sold": rng.integers(1, 13, n),
    }
    return pd.DataFrame(data)


# ------------------------------------------------------------------
# split_features_target
# ------------------------------------------------------------------

def test_target_not_in_X(engineered_df):
    X, y = split_features_target(engineered_df)
    assert TARGET not in X.columns


def test_target_series(engineered_df):
    X, y = split_features_target(engineered_df)
    assert isinstance(y, pd.Series)
    assert y.name == TARGET


def test_cluster_dropped_if_present(engineered_df):
    df = engineered_df.copy()
    df["cluster"] = 0
    X, _ = split_features_target(df)
    assert "cluster" not in X.columns


def test_correct_number_of_features(engineered_df):
    X, _ = split_features_target(engineered_df)
    assert len(X.columns) == len(engineered_df.columns) - 1  # minus price


# ------------------------------------------------------------------
# split_train_test
# ------------------------------------------------------------------

def test_split_sizes(engineered_df):
    X, y = split_features_target(engineered_df)
    X_train, X_test, y_train, y_test = split_train_test(X, y, test_size=0.2)
    assert len(X_train) == 80
    assert len(X_test) == 20


def test_split_reproducibility(engineered_df):
    X, y = split_features_target(engineered_df)
    split1 = split_train_test(X, y, random_state=0)
    split2 = split_train_test(X, y, random_state=0)
    pd.testing.assert_frame_equal(split1[0].reset_index(drop=True), split2[0].reset_index(drop=True))


def test_split_different_seeds(engineered_df):
    X, y = split_features_target(engineered_df)
    X_train_a, _, _, _ = split_train_test(X, y, random_state=1)
    X_train_b, _, _, _ = split_train_test(X, y, random_state=99)
    assert not X_train_a.index.equals(X_train_b.index)


# ------------------------------------------------------------------
# log_transform_target
# ------------------------------------------------------------------

def test_log_transform_values(engineered_df):
    _, y = split_features_target(engineered_df)
    X_train, X_test, y_train, y_test = split_train_test(_, y)
    y_train_log, y_test_log = log_transform_target(y_train, y_test)
    np.testing.assert_allclose(y_train_log, np.log(y_train))
    np.testing.assert_allclose(y_test_log, np.log(y_test))


def test_log_transform_invertible(engineered_df):
    _, y = split_features_target(engineered_df)
    X_train, X_test, y_train, y_test = split_train_test(_, y)
    y_train_log, _ = log_transform_target(y_train, y_test)
    np.testing.assert_allclose(np.exp(y_train_log), y_train, rtol=1e-5)


# ------------------------------------------------------------------
# build_preprocessor
# ------------------------------------------------------------------

def test_preprocessor_is_column_transformer(engineered_df):
    preprocessor = build_preprocessor()
    assert isinstance(preprocessor, ColumnTransformer)


def test_preprocessor_fits_and_transforms(engineered_df):
    X, y = split_features_target(engineered_df)
    X_train, X_test, _, _ = split_train_test(X, y)
    preprocessor = build_preprocessor()
    X_transformed = preprocessor.fit_transform(X_train)
    assert X_transformed.shape[0] == len(X_train)


def test_preprocessor_handles_missing_in_num(engineered_df):
    """years_since_renovation has NaNs — preprocessor must handle them."""
    X, y = split_features_target(engineered_df)
    X_train, X_test, _, _ = split_train_test(X, y)
    preprocessor = build_preprocessor()
    X_transformed = preprocessor.fit_transform(X_train)
    assert not np.isnan(X_transformed).any()


def test_preprocessor_transform_test_no_error(engineered_df):
    X, y = split_features_target(engineered_df)
    X_train, X_test, _, _ = split_train_test(X, y)
    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)
    X_test_transformed = preprocessor.transform(X_test)
    assert X_test_transformed.shape[0] == len(X_test)
