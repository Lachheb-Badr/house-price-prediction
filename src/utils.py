"""
Shared constants and utility functions used across the pipeline.
"""


NUM_FEATURES = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "condition",
    "grade",
    "sqft_above",
    "sqft_basement",
    "lat",
    "long",
    "house_age",
    "years_since_renovation",
]

CAT_FEATURES = [
    "waterfront",
    "view",
    "zipcode",
    "is_renovated",
    "month_sold",
]

TARGET = "price"



def get_feature_names(preprocessor, cat_features=CAT_FEATURES, num_features=NUM_FEATURES):
    """
    Reconstruct the full list of feature names after ColumnTransformer fitting.
    Numerical features keep their names; categorical features are one-hot expanded.

    Parameters
    ----------
    preprocessor : fitted ColumnTransformer
    cat_features : list of str
    num_features : list of str

    Returns
    -------
    list of str
    """
    import numpy as np

    cat_feature_names = (
        preprocessor
        .named_transformers_["cat"]
        .named_steps["encoder"]
        .get_feature_names_out(cat_features)
    )
    return list(np.concatenate([num_features, cat_feature_names]))
