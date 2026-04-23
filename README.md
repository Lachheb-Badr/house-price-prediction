# House Price Prediction

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0-150458?style=flat&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-189fdd?style=flat&logo=xgboost&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688?style=flat&logo=fastapi&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat&logo=jupyter&logoColor=white)

The real estate market is highly dynamic, and predicting house prices accurately is valuable for buyers, sellers, and investors. In this project, we aim to predict the **sale price of houses in King County, Seattle**, using a real-world dataset containing residential home sales between **May 2014 and May 2015**.

The dataset consists of **21,613 observations** and **21 variables**, including **20 explanatory features** describing the physical characteristics of houses, their location, and renovation history, as well as one **target variable (`price`)** representing the house sale price.
The workflow of this project includes:
- Loading and inspecting the data
- Exploratory Data Analysis (EDA)
- Preprocessing (train-test split, scaling, outlier detection)
- Training multiple regression models (Ridge, Decision Tree, XGBoost)
- Hyperparameter tuning
- Model evaluation and saving

The expected outcome is a model capable of accurately predicting house prices and understanding which features have the most influence on pricing.

---


## Models & Results

| Model          | RMSE (Test) | R² (Test) | Notes                        |
|----------------|-------------|-----------|------------------------------|
| Ridge          | ~210,000    | ~0.70     | Trained on log(price)        |
| Random Forest  | ~155,000    | ~0.855    | Default params               |
| XGBoost        | ~148,000    | ~0.869    | Default params               |
| XGBoost Tuned  | ~140,000    | ~0.876    | RandomizedSearchCV (30 iter) |

---

## Key Features

The most influential predictors (from XGBoost feature importances):

- `grade` — overall construction quality
- `sqft_living` — total living area
- `lat` / `long` — geographic location
- `house_age` — years since construction
- `waterfront` — waterfront view presence
