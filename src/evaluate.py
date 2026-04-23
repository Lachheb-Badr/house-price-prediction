"""
Model evaluation: metrics computation and diagnostic plots.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import root_mean_squared_error, r2_score



def compute_metrics(y_true, y_pred, label = ""):
    """
    Compute RMSE and R² on the original price scale.

    Parameters
    ----------
    y_true : array-like of true prices
    y_pred : array-like of predicted prices
    label : optional tag printed with results (e.g. 'Train' / 'Test')

    Returns
    -------
    dict with keys 'rmse' and 'r2'
    """
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    tag = f"[{label}] " if label else ""
    print(f"{tag}RMSE : {rmse:,.0f}")
    print(f"{tag}R²   : {r2:.3f}")
    return {"rmse": rmse, "r2": r2}


def evaluate_on_log_target(model, X_test, y_test_log):
    """
    Generate predictions from a model trained on log(price),
    exponentiate them, and return predictions on the original scale.

    Parameters
    ----------
    model : fitted Pipeline (Ridge trained on log target)
    X_test : test features
    y_test_log : log-transformed test target

    Returns
    -------
    y_pred : np.ndarray on original price scale
    """
    y_pred_log = model.predict(X_test)
    return np.exp(y_pred_log)



def build_error_df(X_test, y_test, y_pred):
    """
    Attach true prices, predictions, residuals, and absolute errors
    to a copy of the test feature set for downstream analysis.

    Returns
    -------
    pd.DataFrame
    """
    df = X_test.copy()
    df["y_true"] = np.array(y_test)
    df["y_pred"] = np.array(y_pred)
    df["residual"] = df["y_true"] - df["y_pred"]
    df["abs_error"] = df["residual"].abs()
    return df



def plot_residuals(error_df, ax=None):
    """KDE plot of residuals with a zero-reference line."""
    if ax is None:
        _, ax = plt.subplots()
    sns.kdeplot(error_df["residual"], fill=True, ax=ax)
    ax.axvline(0, color="red", linestyle="--")
    ax.set_title("Residual Distribution")
    ax.set_xlabel("Residual (True − Predicted)")
    plt.tight_layout()
    plt.show()


def plot_true_vs_predicted(error_df, ax=None):
    """Scatter plot of true vs. predicted prices with an identity line."""
    if ax is None:
        _, ax = plt.subplots()
    ax.scatter(error_df["y_true"], error_df["y_pred"], alpha=0.3)
    lims = [error_df["y_true"].min(), error_df["y_true"].max()]
    ax.plot(lims, lims, "r--", label="Perfect prediction")
    ax.set_xlabel("True Price")
    ax.set_ylabel("Predicted Price")
    ax.set_title("True vs. Predicted Prices")
    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_feature_importances(model_pipeline, feature_names, top_n = 15, color = "steelblue"):
    """
    Horizontal bar chart of the top-N feature importances for
    tree-based models (Random Forest, XGBoost).

    Parameters
    ----------
    model_pipeline : fitted Pipeline with a 'model' step that exposes feature_importances_
    feature_names : full list of feature names after preprocessing
    top_n : number of features to display
    color : bar colour
    """
    importances = model_pipeline.named_steps["model"].feature_importances_
    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
    )

    _, ax = plt.subplots(figsize=(8, 5))
    ax.barh(importance_df["feature"], importance_df["importance"], color=color)
    ax.invert_yaxis()
    ax.set_title(f"Top {top_n} Feature Importances")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.show()
