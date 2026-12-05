import pandas as pd
from sklearn.metrics import (explained_variance_score, mean_absolute_error,
                             mean_absolute_percentage_error,
                             mean_squared_error, median_absolute_error,
                             r2_score, root_mean_squared_error)
from sklearn.pipeline import Pipeline

# Metric function and whether higher values are better.
REGRESSION_METRICS = {
    "MSE": (mean_squared_error, False),
    "RMSE": (root_mean_squared_error, False),
    "MAE": (mean_absolute_error, False),
    "MedAE": (median_absolute_error, False),
    "MAPE": (mean_absolute_percentage_error, False),
    "R2": (r2_score, True),
    "Explained variance": (explained_variance_score, True),
}


def evaluate_regression(model: Pipeline, X, y) -> pd.DataFrame:
    """Evaluate a fitted regression model using multiple metrics."""

    predictions = model.predict(X)

    results = {
        name: metric(y, predictions)
        for name, (metric, _) in REGRESSION_METRICS.items()
    }

    return pd.DataFrame.from_dict(
        results,
        orient="index",
        columns=["score"],
    ).rename_axis("metric")
