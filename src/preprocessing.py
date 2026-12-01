import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pandas.api.types import (
    is_bool_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype
)
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OneHotEncoder
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.utils.validation import check_is_fitted


# Required model input features
FEATURE_COLUMNS = (
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
    "ocean_proximity"
)

NUMERIC_COLUMNS = FEATURE_COLUMNS[:-1]


# feature-schema validator
class HousingSchemaValidator(BaseEstimator, TransformerMixin):
    """Validate the expected housing features and normalize column order."""

    def fit(self, X, y=None):
        self._validate(X)
        self.feature_names_in_ = np.array(FEATURE_COLUMNS, dtype=object)
        self.n_features_in_ = len(FEATURE_COLUMNS)
        return self

    def transform(self, X):
        check_is_fitted(self, "feature_names_in_")
        self._validate(X)

        # Preserve the expected feature order without modifying X.
        result = X.loc[:, self.feature_names_in_].copy()

        # Normalize categorical missing values for SimpleImputer.
        result["ocean_proximity"] = (
            result["ocean_proximity"]
            .astype(object)
            .where(result["ocean_proximity"].notna(), np.nan)
        )

        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return self.feature_names_in_.copy()

    @staticmethod
    def _validate(X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame.")

        if X.columns.has_duplicates:
            raise ValueError("Input contains duplicate column names.")

        missing = [
            col for col in FEATURE_COLUMNS if col not in X.columns
        ]
        unexpected = [
            col for col in X.columns if col not in FEATURE_COLUMNS
        ]

        if missing or unexpected:
            raise ValueError(
                f"Invalid input schema: "
                f"missing={missing}, unexpected={unexpected}"
            )

        invalid_numeric = [
            col for col in NUMERIC_COLUMNS
            if not is_numeric_dtype(X[col]) or is_bool_dtype(X[col])
        ]

        if invalid_numeric:
            raise TypeError(
                f"Expected numeric columns: {invalid_numeric}"
            )

        numeric_values = X.loc[:, NUMERIC_COLUMNS].to_numpy(
            dtype=float,
            na_value=np.nan
        )

        if np.isinf(numeric_values).any():
            raise ValueError(
                "Numeric columns cannot contain infinite values."
            )

        categories = X["ocean_proximity"]
        dtype = categories.dtype

        valid_dtype = (
            is_object_dtype(dtype)
            or is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        )

        if not valid_dtype:
            raise TypeError(
                "ocean_proximity must be string or categorical."
            )

        if not categories.dropna().map(
            lambda value: isinstance(value, str)
        ).all():
            raise TypeError(
                "ocean_proximity contains non-string values."
            )


# -------------------------------------------------------
# 1. Custom cluster similarity transformer
# -------------------------------------------------------

class ClusterSimilarity(BaseEstimator, TransformerMixin):
    """Compute RBF similarities to learned geographic cluster centers."""

    def __init__(self, n_clusters=10, gamma=0.1, random_state=42):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        X = np.asarray(X, dtype=float)

        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters,
            n_init=10,
            random_state=self.random_state
        )
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self

    def transform(self, X):
        check_is_fitted(self, "kmeans_")

        return rbf_kernel(
            np.asarray(X, dtype=float),
            self.kmeans_.cluster_centers_,
            gamma=self.gamma
        )

    def get_feature_names_out(self, input_features=None):
        return np.array([
            f"cluster_{i}_similarity"
            for i in range(self.n_clusters)
        ])


# -------------------------------------------------------
# 2. Reusable transformation functions
# -------------------------------------------------------

def safe_ratio(X):
    """Calculate numerator / denominator, rejecting invalid denominators."""
    X = np.asarray(X, dtype=float)

    if np.any(X[:, 1] <= 0):
        raise ValueError("Ratio denominators must be strictly positive.")

    return X[:, [0]] / X[:, [1]]


def ratio_feature_names(transformer, input_features):
    return ["ratio"]


def safe_log1p(X):
    """Apply log(1 + x) to nonnegative values."""
    X = np.asarray(X, dtype=float)

    if np.any(X < 0):
        raise ValueError("Log-transformed values must be nonnegative.")

    return np.log1p(X)


def age_feature_names(transformer, input_features):
    return ["age_similarity_16", "age_similarity_35"]


def float_to_int(X: np.ndarray):
    return X.astype(int)


# -------------------------------------------------------
# 3. Reusable numerical pipeline
# -------------------------------------------------------

def make_numeric_pipeline(transformer=None, *, scale=True):
    """Impute, optionally transform, and optionally scale numeric features."""
    steps = [
        ("imputer", SimpleImputer(
            strategy="median",
            keep_empty_features=True
        ))
    ]

    if transformer is not None:
        steps.append(("transform", transformer))

    if scale:
        steps.append(("scaler", StandardScaler()))

    return Pipeline(steps)


# -------------------------------------------------------
# 4. Complete preprocessing pipeline
# -------------------------------------------------------

def make_preprocessor(
    *,
    scale=True,
    n_clusters=10,
    age_gamma=0.1,
    geo_gamma=0.1,
    random_state=42
):
    """Build an unfitted California housing preprocessor."""

    def numeric(transformer=None):
        return make_numeric_pipeline(transformer, scale=scale)

    def ratio_pipeline():
        return numeric(FunctionTransformer(
            safe_ratio,
            feature_names_out=ratio_feature_names
        ))

    log_transformer = FunctionTransformer(
        safe_log1p,
        feature_names_out="one-to-one"
    )

    age_transformer = FunctionTransformer(
        rbf_kernel,
        kw_args={
            "Y": [[16], [35]],
            "gamma": age_gamma
        },
        feature_names_out=age_feature_names
    )

    float_to_int_transformer = FunctionTransformer(
        float_to_int,
        feature_names_out="one-to-one"
    )
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent",
            keep_empty_features=True
        )),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )),
        ("float_to_int", float_to_int_transformer)
    ])

    features = ColumnTransformer(
        transformers=[
            (
                "bedrooms_per_room",
                ratio_pipeline(),
                ["total_bedrooms", "total_rooms"]
            ),
            (
                "people_per_room",
                ratio_pipeline(),
                ["population", "total_rooms"]
            ),
            (
                "people_per_household",
                ratio_pipeline(),
                ["population", "households"]
            ),
            (
                "log",
                numeric(log_transformer),
                [
                    "total_rooms",
                    "total_bedrooms",
                    "population",
                    "households",
                    "median_income"
                ]
            ),
            (
                "age_rbf",
                numeric(age_transformer),
                ["housing_median_age"]
            ),
            (
                "cluster_similarity",
                numeric(ClusterSimilarity(
                    n_clusters=n_clusters,
                    gamma=geo_gamma,
                    random_state=random_state
                )),
                ["latitude", "longitude"]
            ),
            (
                "ocean",
                categorical_pipeline,
                ["ocean_proximity"]
            ),
            (
                "age_original",
                numeric(),
                ["housing_median_age"]
            )
        ],
        remainder=numeric(),
        verbose_feature_names_out=True
    ).set_output(transform="pandas")

    return Pipeline([
    	("schema", HousingSchemaValidator()),
    	("features", features)
	])
