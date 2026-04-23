"""
Unit tests for src/feature_engineering.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import pytest

from feature_engineering import (
    drop_uninformative_columns,
    parse_date_features,
    engineer_renovation_features,
    engineer_house_age,
    run_feature_engineering,
    COLS_TO_DROP,
)


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

@pytest.fixture
def raw_row():
    """Minimal raw row matching the King County CSV schema."""
    return pd.DataFrame([{
        "id": 1,
        "date": "20140901T000000",
        "price": 500000,
        "bedrooms": 3,
        "bathrooms": 2.0,
        "sqft_living": 1800,
        "sqft_lot": 5000,
        "floors": 1.0,
        "waterfront": 0,
        "view": 0,
        "condition": 3,
        "grade": 7,
        "sqft_above": 1800,
        "sqft_basement": 0,
        "yr_built": 1990,
        "yr_renovated": 2005,
        "zipcode": 98001,
        "lat": 47.5,
        "long": -122.2,
        "sqft_living15": 1800,
        "sqft_lot15": 5000,
    }])


# ------------------------------------------------------------------
# drop_uninformative_columns
# ------------------------------------------------------------------

def test_drops_expected_columns(raw_row):
    result = drop_uninformative_columns(raw_row)
    for col in COLS_TO_DROP:
        assert col not in result.columns, f"Column '{col}' should have been dropped"


def test_keeps_remaining_columns(raw_row):
    result = drop_uninformative_columns(raw_row)
    kept = [c for c in raw_row.columns if c not in COLS_TO_DROP]
    for col in kept:
        assert col in result.columns


def test_tolerates_missing_cols(raw_row):
    """Should not raise if a column to drop is already absent."""
    partial = raw_row.drop(columns=["id"])
    result = drop_uninformative_columns(partial)
    assert "sqft_living15" not in result.columns


# ------------------------------------------------------------------
# parse_date_features
# ------------------------------------------------------------------

@pytest.fixture
def after_drop(raw_row):
    return drop_uninformative_columns(raw_row)


def test_date_column_removed(after_drop):
    result = parse_date_features(after_drop)
    assert "date" not in result.columns


def test_month_sold_correct(after_drop):
    result = parse_date_features(after_drop)
    assert result["month_sold"].iloc[0] == 9  # September


def test_year_sold_correct(after_drop):
    result = parse_date_features(after_drop)
    assert result["year_sold"].iloc[0] == 2014


# ------------------------------------------------------------------
# engineer_renovation_features
# ------------------------------------------------------------------

@pytest.fixture
def after_date(after_drop):
    return parse_date_features(after_drop)


def test_is_renovated_true_when_yr_renovated_nonzero(after_date):
    result = engineer_renovation_features(after_date)
    assert result["is_renovated"].iloc[0] == 1


def test_is_renovated_false_when_yr_renovated_zero(after_date):
    df = after_date.copy()
    df["yr_renovated"] = 0
    result = engineer_renovation_features(df)
    assert result["is_renovated"].iloc[0] == 0


def test_years_since_renovation_correct(after_date):
    result = engineer_renovation_features(after_date)
    # year_sold=2014, yr_renovated=2005 → 9
    assert result["years_since_renovation"].iloc[0] == 9


def test_years_since_renovation_nan_when_not_renovated(after_date):
    df = after_date.copy()
    df["yr_renovated"] = 0
    result = engineer_renovation_features(df)
    assert np.isnan(result["years_since_renovation"].iloc[0])


def test_yr_renovated_dropped(after_date):
    result = engineer_renovation_features(after_date)
    assert "yr_renovated" not in result.columns


# ------------------------------------------------------------------
# engineer_house_age
# ------------------------------------------------------------------

@pytest.fixture
def after_renovation(after_date):
    return engineer_renovation_features(after_date)


def test_house_age_correct(after_renovation):
    result = engineer_house_age(after_renovation)
    # year_sold=2014, yr_built=1990 → 24
    assert result["house_age"].iloc[0] == 24


def test_yr_built_dropped(after_renovation):
    result = engineer_house_age(after_renovation)
    assert "yr_built" not in result.columns


def test_year_sold_dropped(after_renovation):
    result = engineer_house_age(after_renovation)
    assert "year_sold" not in result.columns


# ------------------------------------------------------------------
# run_feature_engineering (end-to-end)
# ------------------------------------------------------------------

def test_run_feature_engineering_shape(raw_row):
    result = run_feature_engineering(raw_row)
    # Original 21 cols → drop 3 (id, sqft_living15, sqft_lot15) + drop date
    # + add month_sold, year_sold (then drop year_sold), is_renovated,
    #   years_since_renovation, house_age → net change should be verifiable
    expected_cols = {
        "price", "bedrooms", "bathrooms", "sqft_living", "sqft_lot",
        "floors", "waterfront", "view", "condition", "grade",
        "sqft_above", "sqft_basement", "zipcode", "lat", "long",
        "month_sold", "is_renovated", "years_since_renovation", "house_age",
    }
    assert expected_cols == set(result.columns)


def test_run_feature_engineering_no_date_col(raw_row):
    result = run_feature_engineering(raw_row)
    assert "date" not in result.columns


def test_run_feature_engineering_no_raw_year_cols(raw_row):
    result = run_feature_engineering(raw_row)
    assert "yr_built" not in result.columns
    assert "yr_renovated" not in result.columns
    assert "year_sold" not in result.columns
