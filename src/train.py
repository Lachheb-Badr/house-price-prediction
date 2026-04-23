"""
Model training and hyperparameter tuning.

Includes:
- Ridge regression (trained on log-price)
- Random Forest regressor
- XGBoost regressor
- Randomized search for XGBoost hyperparameter tuning
"""

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from preprocessing import build_preprocessor


def build_ridge(preprocessor, alpha = 1.0):
    """
    Ridge regression pipeline.
    Note: should be trained on log(price); predictions must be
    exponentiated before evaluation on the original scale.

    Parameters
    ----------
    preprocessor : ColumnTransformer
    alpha : regularisation strength

    Returns
    -------
    unfitted Pipeline
    """
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", Ridge(alpha=alpha)),
    ])


def build_random_forest(preprocessor, n_estimators = 100, max_depth = 20, random_state = 42):
    """
    Random Forest pipeline (trained on raw price).

    Parameters
    ----------
    preprocessor : ColumnTransformer
    n_estimators : number of trees
    max_depth : maximum tree depth
    random_state : reproducibility seed

    Returns
    -------
    unfitted Pipeline
    """
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
        )),
    ])


def build_xgboost(preprocessor, n_estimators = 100, learning_rate = 0.1, max_depth = 6, random_state = 42):
    """
    XGBoost pipeline (trained on raw price).

    Parameters
    ----------
    preprocessor : ColumnTransformer
    n_estimators : number of boosting rounds
    learning_rate : step size shrinkage
    max_depth : maximum tree depth
    random_state : reproducibility seed

    Returns
    -------
    unfitted Pipeline
    """
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", XGBRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=random_state,
            objective="reg:squarederror",
        )),
    ])




def tune_xgboost(
    preprocessor,
    X_train,
    y_train,
    n_iter = 30,
    cv = 5,
    random_state = 42,
):
    """
    Run a RandomizedSearchCV over XGBoost hyperparameters.

    Parameters
    ----------
    preprocessor : ColumnTransformer
    X_train, y_train : training data
    n_iter : number of parameter settings sampled
    cv : number of cross-validation folds
    random_state : reproducibility seed

    Returns
    -------
    Fitted RandomizedSearchCV object.
    Access best model via .best_estimator_
    """
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", XGBRegressor(objective="reg:squarederror", random_state=random_state)),
    ])

    param_distributions = {
        "model__n_estimators": [200, 400, 600],
        "model__max_depth": [3, 5, 6, 8],
        "model__learning_rate": [0.01, 0.05, 0.1],
        "model__subsample": [0.7, 0.8, 1.0],
        "model__colsample_bytree": [0.7, 0.8, 1.0],
        "model__min_child_weight": [1, 3, 5],
    }

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        verbose=1,
        random_state=random_state,
    )

    search.fit(X_train, y_train)
    return search



def save_model(model, path):
    """Persist a fitted pipeline to disk using joblib."""
    joblib.dump(model, path)
    print(f"Model saved → {path}")


def load_model(path):
    """Load a persisted pipeline from disk."""
    return joblib.load(path)
