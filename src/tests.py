"""Automated tests for the final housing regression pipeline."""
import unittest
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import (explained_variance_score, mean_absolute_error,
                             mean_absolute_percentage_error,
                             mean_squared_error, median_absolute_error,
                             r2_score, root_mean_squared_error)
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

# ============================================================
# Configuration
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent

MODEL_PATH = ROOT_DIR / "../artifacts/models/final_model.joblib"
TEST_DATA_PATH = ROOT_DIR / "../data/processed/housing_test.csv"

TARGET = "median_house_value"
FEATURE_FRACTION = 0.75
EXPECTED_N_CLUSTERS = 30
EXPECTED_N_FEATURES = 35

FEATURE_COLUMNS = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
    "ocean_proximity",
]

EXPECTED_PARAMS = {
    "l2_regularization": 0.23103670961819306,
    "learning_rate": 0.04296612510167455,
    "max_iter": 550,
    "max_leaf_nodes": 67,
    "min_samples_leaf": 75,
}

EXPECTED_METRICS = {
    "MSE": 1.631476e9,
    "RMSE": 40391.53,
    "MAE": 26351.69,
    "MedAE": 16668.23,
    "MAPE": 0.1473,
    "R2": 0.8748,
    "Explained variance": 0.8748,
}

METRIC_FUNCTIONS = {
    "MSE": mean_squared_error,
    "RMSE": root_mean_squared_error,
    "MAE": mean_absolute_error,
    "MedAE": median_absolute_error,
    "MAPE": mean_absolute_percentage_error,
    "R2": r2_score,
    "Explained variance": explained_variance_score,
}

METRIC_RTOL = 0.005


# ============================================================
# Test utilities
# ============================================================

@lru_cache(maxsize=1)
def load_model() -> Pipeline:
    """Load the saved model once per test session."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return joblib.load(MODEL_PATH)


def create_sample_data() -> pd.DataFrame:
    """Create representative synthetic housing inputs."""
    return pd.DataFrame([
        {
            "longitude": -118.25,
            "latitude": 34.05,
            "housing_median_age": 25,
            "total_rooms": 1800,
            "total_bedrooms": 360,
            "population": 950,
            "households": 330,
            "median_income": 4.5,
            "ocean_proximity": "<1H OCEAN",
        },
        {
            "longitude": -119.79,
            "latitude": 36.74,
            "housing_median_age": 18,
            "total_rooms": 2500,
            "total_bedrooms": 500,
            "population": 1200,
            "households": 450,
            "median_income": 3.2,
            "ocean_proximity": "INLAND",
        },
    ], columns=FEATURE_COLUMNS)


# ============================================================
# Model integrity and configuration tests
# ============================================================

class TestModelIntegrity(unittest.TestCase):
    """Verify the saved model and its optimized configuration."""

    @classmethod
    def setUpClass(cls):
        cls.model = load_model()

    def test_pipeline_type(self):
        """The saved artifact must be a complete sklearn pipeline."""
        self.assertIsInstance(self.model, Pipeline)

    def test_final_estimator_type(self):
        """The final estimator must be HistGradientBoosting."""
        estimator = self.model.steps[-1][1]

        self.assertIsInstance(
            estimator,
            HistGradientBoostingRegressor,
        )

    def test_model_is_fitted(self):
        """The saved model must already be trained."""
        check_is_fitted(self.model)
        check_is_fitted(self.model.steps[-1][1])

    def test_optimized_hyperparameters(self):
        """Verify that the optimized parameters were preserved."""
        estimator = self.model.steps[-1][1]
        actual_params = estimator.get_params()

        for name, expected in EXPECTED_PARAMS.items():
            with self.subTest(parameter=name):
                self.assertAlmostEqual(
                    actual_params[name],
                    expected,
                    places=10,
                )

    def test_cluster_count(self):
        """Verify the optimized geographical cluster count."""
        cluster_params = {
            key: value
            for key, value in self.model.get_params(deep=True).items()
            if key.endswith("__n_clusters")
        }

        self.assertEqual(len(cluster_params), 1)

        self.assertEqual(
            next(iter(cluster_params.values())),
            EXPECTED_N_CLUSTERS,
        )

    def test_feature_selection(self):
        """Verify the fitted feature selector and retained dimensions."""
        self.assertIn("feature_selection", self.model.named_steps)

        selector = self.model.named_steps["feature_selection"]

        self.assertIsInstance(selector, SelectFromModel)
        check_is_fitted(selector)

        selected_count = int(selector.get_support().sum())

        expected_count = int(
            np.ceil(selector.n_features_in_ * FEATURE_FRACTION)
        )

        self.assertEqual(selected_count, expected_count)
        self.assertEqual(selected_count, EXPECTED_N_FEATURES)

        self.assertEqual(
            self.model.steps[-1][1].n_features_in_,
            selected_count,
        )


# ============================================================
# Prediction and input-handling tests
# ============================================================

class TestModelPrediction(unittest.TestCase):
    """Verify inference behavior using synthetic inputs."""

    @classmethod
    def setUpClass(cls):
        cls.model = load_model()

    def setUp(self):
        self.X = create_sample_data()

    def assert_valid_predictions(self, predictions, expected_size):
        """Check prediction shape, numerical validity and positivity."""
        predictions = np.asarray(predictions)

        self.assertEqual(predictions.shape, (expected_size,))
        self.assertTrue(np.isfinite(predictions).all())
        self.assertTrue((predictions > 0).all())

    def test_single_prediction(self):
        """The model must support single-sample inference."""
        predictions = self.model.predict(self.X.iloc[:1])

        self.assert_valid_predictions(predictions, 1)

    def test_batch_prediction(self):
        """The model must support multiple samples."""
        predictions = self.model.predict(self.X)

        self.assert_valid_predictions(predictions, len(self.X))

    def test_prediction_reproducibility(self):
        """Repeated predictions must produce consistent results."""
        first = self.model.predict(self.X)
        second = self.model.predict(self.X)

        np.testing.assert_allclose(
            first,
            second,
            rtol=1e-10,
            atol=1e-8,
        )

    def test_single_batch_consistency(self):
        """A sample's prediction must not depend on batch size."""
        single = self.model.predict(self.X.iloc[:1])
        batch = self.model.predict(self.X)

        np.testing.assert_allclose(
            single,
            batch[:1],
            rtol=1e-10,
            atol=1e-8,
        )

    def test_missing_bedrooms(self):
        """The preprocessing pipeline must handle missing bedrooms."""
        self.X.loc[0, "total_bedrooms"] = np.nan

        predictions = self.model.predict(self.X)

        self.assert_valid_predictions(predictions, len(self.X))

    def test_missing_required_feature(self):
        """Prediction must fail when a required column is missing."""
        invalid_input = self.X.drop(columns="median_income")

        with self.assertRaises((ValueError, KeyError)):
            self.model.predict(invalid_input)

    def test_column_order_independence(self):
        """Column order should not affect a name-based pipeline."""
        original = self.model.predict(self.X)
        reordered = self.model.predict(self.X[FEATURE_COLUMNS[::-1]])

        np.testing.assert_allclose(
            original,
            reordered,
            rtol=1e-10,
            atol=1e-8,
        )

    def test_input_data_not_modified(self):
        """Prediction must not modify the original input DataFrame."""
        original = self.X.copy(deep=True)

        self.model.predict(self.X)

        pd.testing.assert_frame_equal(self.X, original)

    def test_all_ocean_categories(self):
        """All known ocean proximity categories must be supported."""
        categories = [
            "<1H OCEAN",
            "INLAND",
            "ISLAND",
            "NEAR BAY",
            "NEAR OCEAN",
        ]

        for category in categories:
            with self.subTest(category=category):
                sample = self.X.iloc[:1].copy()
                sample["ocean_proximity"] = category

                predictions = self.model.predict(sample)

                self.assert_valid_predictions(predictions, 1)


# ============================================================
# Dataset and model performance tests
# ============================================================

class TestModelPerformance(unittest.TestCase):
    """Verify held-out dataset integrity and reference performance."""

    @classmethod
    def setUpClass(cls):
        cls.model = load_model()

        if not TEST_DATA_PATH.is_file():
            raise FileNotFoundError(
                f"Test dataset not found: {TEST_DATA_PATH}"
            )

        cls.test_data = pd.read_csv(TEST_DATA_PATH)

    def test_dataset_schema(self):
        """The test dataset must contain all required columns."""
        required_columns = set(FEATURE_COLUMNS + [TARGET])

        missing_columns = required_columns.difference(
            self.test_data.columns
        )

        self.assertFalse(
            missing_columns,
            f"Missing columns: {missing_columns}",
        )

        self.assertGreater(len(self.test_data), 0)

    def test_target_validity(self):
        """The target must contain finite, positive numeric values."""
        target = self.test_data[TARGET]

        self.assertTrue(pd.api.types.is_numeric_dtype(target))
        self.assertTrue(np.isfinite(target).all())
        self.assertTrue((target > 0).all())

    def test_reference_performance(self):
        """Reproduce the recorded performance of the final model."""
        X_test = self.test_data[FEATURE_COLUMNS]
        y_test = self.test_data[TARGET]

        predictions = self.model.predict(X_test)

        self.assertEqual(predictions.shape, (len(X_test),))
        self.assertTrue(np.isfinite(predictions).all())

        actual_metrics = {
            name: metric(y_test, predictions)
            for name, metric in METRIC_FUNCTIONS.items()
        }

        print("\n\nFinal model performance:")

        results = pd.DataFrame({
            "expected": EXPECTED_METRICS,
            "actual": actual_metrics,
        })

        print(results.to_string(float_format=lambda x: f"{x:,.6f}"))
        print()

        for name, expected in EXPECTED_METRICS.items():
            with self.subTest(metric=name):
                actual = actual_metrics[name]

                self.assertTrue(
                    np.isclose(
                        actual,
                        expected,
                        rtol=METRIC_RTOL,
                        atol=0,
                    ),
                    f"{name}: expected {expected}, got {actual}",
                )


# ============================================================
# Test execution
# ============================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
