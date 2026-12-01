from time import perf_counter
from pprint import pprint

import numpy as np
import pandas as pd
import optuna

from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import KFold, cross_validate
from joblib import parallel_config
from sklearn.preprocessing import FunctionTransformer
from optuna.samplers import TPESampler
from threadpoolctl import threadpool_limits


def sanitize_feature_names(feature_names) -> pd.Index:
    """Replace characters prohibited in XGBoost feature names."""
    names = (
        pd.Index(feature_names)
        .str.replace("<", "lower_than_", regex=False)
        .str.replace("[", "_", regex=False)
        .str.replace("]", "_", regex=False)
    )

    if not names.is_unique:
        raise ValueError("Duplicate feature names after sanitization.")

    return names


def fix_feature_names(X: pd.DataFrame) -> pd.DataFrame:
    """Sanitize column names while preserving data and column order."""
    return X.set_axis(
        sanitize_feature_names(X.columns),
        axis="columns",
    )


def get_sanitized_feature_names(transformer, input_features):
    """Return the transformed feature names for scikit-learn."""
    return sanitize_feature_names(input_features).to_numpy()


name_correction = FunctionTransformer(
    func=fix_feature_names,
    feature_names_out=get_sanitized_feature_names,
    validate=False,
)


# model factory
def build_regression_models(preprocessor, preprocessor_scaled, random_state: int = 42) -> dict[str, Pipeline]:
    """Build independent preprocessing and regression pipelines."""
    return {
        "DummyRegressor": make_pipeline(
            clone(preprocessor),
            DummyRegressor(strategy="mean"),
        ),

        "LinearRegression": make_pipeline(
            clone(preprocessor_scaled),
            LinearRegression(),
        ),

        "TransformedTargetRegressor": make_pipeline(
            clone(preprocessor_scaled),
            TransformedTargetRegressor(
                regressor=LinearRegression(),
                func=np.log1p,
                inverse_func=np.expm1,
            ),
        ),

        "DecisionTreeRegressor": make_pipeline(
            clone(preprocessor),
            DecisionTreeRegressor(random_state=random_state),
        ),

        "RandomForestRegressor": make_pipeline(
            clone(preprocessor),
            RandomForestRegressor(
                n_estimators=100,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),

        "AdaBoostRegressor": make_pipeline(
            clone(preprocessor),
            AdaBoostRegressor(
                n_estimators=100,
                random_state=random_state,
            ),
        ),

        "GradientBoostingRegressor": make_pipeline(
            clone(preprocessor),
            GradientBoostingRegressor(random_state=random_state),
        ),

        "SVR": make_pipeline(
            clone(preprocessor_scaled),
            TransformedTargetRegressor(
                regressor=SVR(C=10.0, epsilon=0.1),
                transformer=StandardScaler(),
            ),
        ),

        "KNeighborsRegressor": make_pipeline(
            clone(preprocessor_scaled),
            KNeighborsRegressor(
                n_neighbors=10,
                n_jobs=-1,
            ),
        ),

        "HistGradientBoostingRegressor": make_pipeline(
            clone(preprocessor),
            HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.05,
                early_stopping=False,
                random_state=random_state,
            ),
        ),

        "XGBRegressor": make_pipeline(
            clone(preprocessor),
            clone(name_correction),
            XGBRegressor(
                objective="reg:squarederror",
                n_estimators=100,
                tree_method="hist",
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
    }


def fit_and_evaluate_train(models: dict[str, Pipeline], X_train, y_train, verbose: bool = True) -> tuple[dict[str, Pipeline], pd.DataFrame]:
    """Fit regressors and evaluate in-sample RMSE and training time."""
    fitted_models = {}
    results = []

    total_models = len(models)
    process_start = perf_counter()

    if verbose:
        print(f"Starting training for {total_models} models...\n", flush=True)

    for index, (name, model) in enumerate(models.items(), start=1):

        if verbose:
            print(f"[{index}/{total_models}] Training {name}...", flush=True)

        start = perf_counter()

        model.fit(X_train, y_train)
        fit_seconds = perf_counter() - start

        if verbose:
            print(f"  Fitting completed in {fit_seconds:.2f}s.", flush=True)
            print("  Calculating training RMSE...", flush=True)

        predictions = model.predict(X_train)
        train_rmse = root_mean_squared_error(y_train, predictions)

        fitted_models[name] = model
        results.append({
            "model": name,
            "train_rmse": train_rmse,
            "fit_seconds": fit_seconds,
        })

        if verbose:
            print(f"  Training RMSE: ${train_rmse:,.2f}\n", flush=True)

    results_df = (
        pd.DataFrame(results)
        .sort_values("train_rmse")
        .reset_index(drop=True)
    )

    if verbose:
        elapsed = perf_counter() - process_start
        print(
            f"Training and evaluation completed successfully.\n"
            f"Models evaluated: {total_models}/{total_models}\n"
            f"Total execution time: {elapsed:.2f}s",
            flush=True,
        )

    return fitted_models, results_df


def cross_validate_models(models: dict[str, Pipeline], X_train, y_train, cv: KFold | None = None, n_jobs: int = 2, verbose: bool = True) -> pd.DataFrame:
    """Evaluate regression pipelines using cross-validation and RMSE."""

    if cv is None:
        cv = KFold(n_splits=5, shuffle=True, random_state=42)

    splits = list(cv.split(X_train, y_train))
    results = []

    total_models = len(models)
    n_folds = len(splits)
    process_start = perf_counter()

    if verbose:
        print(
            f"Starting {n_folds}-fold cross-validation...\n"
            f"Models: {total_models} | Total fits: {total_models * n_folds}\n",
            flush=True,
        )

    with parallel_config(backend="loky", inner_max_num_threads=1):

        for index, (name, model) in enumerate(models.items(), start=1):

            if verbose:
                print(
                    f"[{index}/{total_models}] Cross-validating {name}...",
                    flush=True,
                )

            start = perf_counter()
            estimator = clone(model)

            # Prevent nested parallelism.
            thread_params = {
                key: 1
                for key in estimator.get_params(deep=True)
                if key == "n_jobs" or key.endswith("__n_jobs")
            }
            estimator.set_params(**thread_params)

            scores = cross_validate(
                estimator,
                X_train,
                y_train,
                cv=splits,
                scoring="neg_root_mean_squared_error",
                return_train_score=True,
                n_jobs=n_jobs,
                error_score="raise",
            )

            train_rmse = -scores["train_score"]
            val_rmse = -scores["test_score"]

            results.append({
                "model": name,
                "mean_train_rmse": train_rmse.mean(),
                "mean_val_rmse": val_rmse.mean(),
                "std_val_rmse": val_rmse.std(ddof=1),
                "rmse_gap": val_rmse.mean() - train_rmse.mean(),
                "mean_fit_seconds": scores["fit_time"].mean(),
            })

            if verbose:
                elapsed = perf_counter() - start

                print(
                    f"  All {n_folds} folds completed in {elapsed:.2f}s.\n"
                    f"  Mean training RMSE:   ${train_rmse.mean():,.2f}\n"
                    f"  Mean validation RMSE: ${val_rmse.mean():,.2f}\n"
                    f"  Validation RMSE SD:   ${val_rmse.std(ddof=1):,.2f}\n",
                    flush=True,
                )

    results_df = (
        pd.DataFrame(results)
        .sort_values("mean_val_rmse")
        .reset_index(drop=True)
    )

    if verbose:
        elapsed = perf_counter() - process_start

        print(
            f"Cross-validation completed successfully.\n"
            f"Models evaluated: {total_models}/{total_models}\n"
            f"Total fits completed: {total_models * n_folds}\n"
            f"Total execution time: {elapsed:.2f}s",
            flush=True,
        )

    return results_df


def suggest_params(trial: optuna.Trial, name: str) -> dict:
    """Suggest model-specific hyperparameters."""

    if name == "HistGradientBoostingRegressor":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.15, log=True),
            "max_iter": trial.suggest_int("max_iter", 150, 600, step=50),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 127, log=True),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 80),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-4, 100, log=True),
        }

    if name == "XGBRegressor":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 30, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.05, 30, log=True),
        }

    if name == "RandomForestRegressor":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
            "max_depth": trial.suggest_categorical("max_depth", [None, 8, 12, 16, 20, 24, 32]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 12),
            "max_features": trial.suggest_float("max_features", 0.45, 1.0),
            "max_samples": trial.suggest_float("max_samples", 0.65, 1.0),
        }

    if name == "GradientBoostingRegressor":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "max_features": trial.suggest_float("max_features", 0.6, 1.0),
        }

    if name == "SVR":
        return {
            "C": trial.suggest_float("C", 0.3, 60.0, log=True),
            "epsilon": trial.suggest_float("epsilon", 0.02, 0.3, log=True),
            "gamma": trial.suggest_float("gamma", 0.003, 0.3, log=True),
        }

    if name == "KNeighborsRegressor":
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, 40),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "p": trial.suggest_categorical("p", [1, 2]),
        }

    raise ValueError(f"Unsupported model: {name}")


def configure_pipeline(name: str, base_pipeline: Pipeline, params: dict) -> Pipeline:
    """Clone a pipeline and configure its estimator hyperparameters."""

    estimator = clone(base_pipeline)

    prefix = estimator.steps[-1][0] + "__"

    if name == "SVR":
        prefix += "regressor__"

    estimator.set_params(**{
        prefix + key: value
        for key, value in params.items()
    })

    return estimator


def evaluate_cv(estimator: Pipeline, X, y, splits, n_jobs: int = 2, return_train_score: bool = False) -> dict:
    """Evaluate a pipeline using fixed cross-validation splits."""

    estimator = clone(estimator)

    # Prevent nested parallelism.
    thread_params = {
        key: 1
        for key in estimator.get_params(deep=True)
        if key == "n_jobs" or key.endswith("__n_jobs")
    }

    estimator.set_params(**thread_params)

    with threadpool_limits(limits=1), parallel_config(
        backend="loky",
        inner_max_num_threads=1,
    ):
        return cross_validate(
            estimator,
            X,
            y,
            cv=splits,
            scoring="neg_root_mean_squared_error",
            return_train_score=return_train_score,
            n_jobs=n_jobs,
            error_score="raise",
        )


def tune_model(name: str, models: dict[str, Pipeline], X_train, y_train, splits, n_trials: int, n_jobs: int = 2, random_state: int = 42) -> tuple[optuna.Study, Pipeline, dict]:
    """Optimize a regression pipeline and evaluate its best configuration."""

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, name)

        estimator = configure_pipeline(
            name,
            models[name],
            params,
        )

        scores = evaluate_cv(
            estimator,
            X_train,
            y_train,
            splits,
            n_jobs=n_jobs,
        )

        return float(-scores["test_score"].mean())

    print(f"\nStarting optimization: {name}", flush=True)
    print(f"Trials: {n_trials} | Folds: {len(splits)}", flush=True)

    start = perf_counter()

    study = optuna.create_study(
        study_name=name,
        direction="minimize",
        sampler=TPESampler(
            seed=random_state,
            n_startup_trials=5,
        ),
    )

    study.optimize(
        objective,
        n_trials=n_trials,
        n_jobs=1,
        show_progress_bar=True,
    )

    tuning_seconds = perf_counter() - start

    print("\nOptimization completed.", flush=True)
    print("Evaluating the best configuration...", flush=True)

    best_pipeline = configure_pipeline(
        name,
        models[name],
        study.best_params,
    )

    scores = evaluate_cv(
        best_pipeline,
        X_train,
        y_train,
        splits,
        n_jobs=n_jobs,
        return_train_score=True,
    )

    train_rmse = -scores["train_score"]
    val_rmse = -scores["test_score"]

    result = {
        "model": name,
        "mean_train_rmse": train_rmse.mean(),
        "mean_val_rmse": val_rmse.mean(),
        "std_val_rmse": val_rmse.std(ddof=1),
        "rmse_gap": val_rmse.mean() - train_rmse.mean(),
        "mean_fit_seconds": scores["fit_time"].mean(),
        "tuning_seconds": tuning_seconds,
        "n_trials": len(study.trials),
    }

    print(f"\n{name} optimization and evaluation completed successfully.", flush=True)

    return study, best_pipeline, result


def display_tuning_result(study: optuna.Study, result: dict) -> None:
    """Display the best hyperparameters and optimization results."""

    print("\nBest hyperparameters:")
    pprint(study.best_params)

    print("\nPerformance summary:")

    print(f"Training RMSE:     ${result['mean_train_rmse']:,.2f}")
    print(f"Validation RMSE:   ${result['mean_val_rmse']:,.2f}")
    print(f"Validation RMSE SD:${result['std_val_rmse']:,.2f}")
    print(f"Generalization gap:${result['rmse_gap']:,.2f}")
    print(f"Mean fitting time: {result['mean_fit_seconds']:.2f}s")
    print(f"Total tuning time: {result['tuning_seconds'] / 60:.2f} minutes")
    print(f"Completed trials:  {result['n_trials']}")
