"""
Feature engineering transformations applied to the raw King County dataset.

Steps
-----
1. Drop uninformative / leaky columns.
2. Parse the sale date and extract month + year sold.
3. Engineer renovation features (is_renovated, years_since_renovation).
4. Compute house age at time of sale.
"""

import numpy as np
import pandas as pd


COLS_TO_DROP = ["id", "sqft_living15", "sqft_lot15"]


def drop_uninformative_columns(df):
    """
    Drop columns that are identifiers or post-sale measurements that
    would introduce data leakage.

    Parameters
    ----------
    df : raw DataFrame

    Returns
    -------
    pd.DataFrame
    """
    return df.drop(columns=[c for c in COLS_TO_DROP if c in df.columns])


def parse_date_features(df):
    """
    Convert the 'date' column (format YYYYMMDDTHHMMSS) to datetime,
    extract 'month_sold' and 'year_sold', then drop the original column.

    Parameters
    ----------
    df : DataFrame (after dropping uninformative columns)

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%dT%H%M%S")
    df["month_sold"] = df["date"].dt.month
    df["year_sold"] = df["date"].dt.year
    df = df.drop(columns=["date"])
    return df


def engineer_renovation_features(df):
    """
    Create binary 'is_renovated' and continuous 'years_since_renovation'
    from 'yr_renovated'. Houses never renovated get NaN for the latter.
    Drops the original 'yr_renovated' column.

    Parameters
    ----------
    df : DataFrame (must contain 'yr_renovated' and 'year_sold')

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()
    df["is_renovated"] = (df["yr_renovated"] > 0).astype(int)
    df["years_since_renovation"] = df["year_sold"] - df["yr_renovated"]
    df.loc[df["yr_renovated"] == 0, "years_since_renovation"] = np.nan
    df = df.drop(columns=["yr_renovated"])
    return df


def engineer_house_age(df):
    """
    Compute 'house_age' as the number of years between construction
    and sale. Drops 'yr_built' and 'year_sold' afterwards.

    Parameters
    ----------
    df : DataFrame (must contain 'yr_built' and 'year_sold')

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()
    df["house_age"] = df["year_sold"] - df["yr_built"]
    df = df.drop(columns=["yr_built", "year_sold"])
    return df


def run_feature_engineering(df):
    """
    Apply the full feature engineering pipeline in order.

    Parameters
    ----------
    df : raw DataFrame loaded from CSV

    Returns
    -------
    pd.DataFrame ready for EDA and preprocessing
    """
    df = drop_uninformative_columns(df)
    df = parse_date_features(df)
    df = engineer_renovation_features(df)
    df = engineer_house_age(df)
    return df
