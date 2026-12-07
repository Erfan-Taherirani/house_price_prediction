"""
This module consists of used functions for modeling in this project.
"""
from functools import partial
from pprint import pprint
from time import perf_counter

import numpy as np
import optuna
import pandas as pd
from joblib import parallel_config
from optuna.samplers import TPESampler
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (AdaBoostRegressor, ExtraTreesRegressor,
                              GradientBoostingRegressor,
                              HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (explained_variance_score, make_scorer,
                             mean_absolute_error,
                             mean_absolute_percentage_error,
                             mean_squared_error, median_absolute_error,
                             r2_score, root_mean_squared_error)
from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor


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


def suggest_joint_params(trial: optuna.Trial, name: str) -> dict:
    """Suggest preprocessing and estimator hyperparameters."""

    return {
        "n_clusters": trial.suggest_int(
            "n_clusters", 5, 40, step=5
        ),
        **suggest_params(trial, name),
    }


def configure_pipeline(name: str, base_pipeline: Pipeline, params: dict) -> Pipeline:
    """Configure preprocessing and estimator hyperparameters."""

    estimator = clone(base_pipeline)
    params = params.copy()

    if "n_clusters" in params:
        n_clusters = params.pop("n_clusters")
        preprocessor_name = estimator.steps[0][0]

        cluster_keys = [
            key
            for key in estimator.get_params(deep=True)
            if key.startswith(f"{preprocessor_name}__")
            and key.endswith("__n_clusters")
        ]

        if len(cluster_keys) != 1:
            raise ValueError(
                "Expected exactly one geographical n_clusters parameter. "
                f"Found: {cluster_keys}"
            )

        estimator.set_params(**{
            cluster_keys[0]: n_clusters
        })

    prefix = estimator.steps[-1][0] + "__"

    if name == "SVR":
        prefix += "regressor__"

    estimator.set_params(**{
        prefix + key: value
        for key, value in params.items()
    })

    return estimator


def tune_model(name: str, models: dict[str, Pipeline], X_train, y_train, splits, n_trials: int, n_jobs: int = 2, random_state: int = 42) -> tuple[optuna.Study, Pipeline, dict]:
    """Optimize a regression pipeline and evaluate its best configuration."""

    def objective(trial: optuna.Trial) -> float:
        params = suggest_joint_params(trial, name)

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


def feature_budget(X, *, fraction: float) -> int:
    """Calculate the number of features to retain."""
    return max(1, int(np.ceil(X.shape[1] * fraction)))


def build_feature_selection_pipeline(base_pipeline: Pipeline, fraction: float, random_state: int = 42) -> Pipeline:
    """Insert a model-based feature selector into an existing pipeline."""

    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in the interval (0, 1].")

    candidate = clone(base_pipeline)

    if fraction == 1.0:
        return candidate

    selector = SelectFromModel(
        estimator=ExtraTreesRegressor(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=1,
        ),
        threshold=-np.inf,
        max_features=partial(
            feature_budget,
            fraction=fraction,
        ),
    ).set_output(transform="pandas")

    return Pipeline(
        steps=[
            *candidate.steps[:-1],
            ("feature_selection", selector),
            candidate.steps[-1],
        ],
        memory=candidate.memory,
        verbose=candidate.verbose,
    )


def build_tuning_comparison(cv_results: pd.DataFrame, tuning_results: dict) -> pd.DataFrame:
    """Compare baseline and optimized regression performance."""

    baseline = cv_results[
        [
            "model",
            "mean_train_rmse",
            "mean_val_rmse",
            "rmse_gap",
            "mean_fit_seconds",
        ]
    ].rename(columns={
        "mean_train_rmse": "baseline_train_rmse",
        "mean_val_rmse": "baseline_val_rmse",
        "rmse_gap": "baseline_rmse_gap",
        "mean_fit_seconds": "baseline_fit_seconds",
    })

    tuned = pd.DataFrame(tuning_results.values()).rename(columns={
        "mean_train_rmse": "tuned_train_rmse",
        "mean_val_rmse": "tuned_val_rmse",
        "std_val_rmse": "tuned_val_rmse_std",
        "rmse_gap": "tuned_rmse_gap",
        "mean_fit_seconds": "tuned_fit_seconds",
    })

    comparison = tuned.merge(
        baseline,
        on="model",
        how="left",
        validate="one_to_one",
    )

    if comparison["baseline_val_rmse"].isna().any():
        raise ValueError("Baseline results are missing for some tuned models.")

    comparison["rmse_reduction"] = (
        comparison["baseline_val_rmse"]
        - comparison["tuned_val_rmse"]
    )

    comparison["improvement_pct"] = (
        comparison["rmse_reduction"]
        / comparison["baseline_val_rmse"]
        * 100
    )

    comparison["tuning_minutes"] = (
        comparison["tuning_seconds"] / 60
    )

    columns = [
        "model",
        "baseline_val_rmse",
        "tuned_val_rmse",
        "rmse_reduction",
        "improvement_pct",
        "baseline_train_rmse",
        "tuned_train_rmse",
        "tuned_val_rmse_std",
        "baseline_rmse_gap",
        "tuned_rmse_gap",
        "baseline_fit_seconds",
        "tuned_fit_seconds",
        "tuning_minutes",
        "n_trials",
    ]

    return (
        comparison[columns]
        .sort_values("tuned_val_rmse")
        .reset_index(drop=True)
    )


def summarize_cv_metrics(scores: dict) -> pd.DataFrame:
    """Summarize training and validation regression metrics."""

    results = []

    for name, (_, higher_is_better) in REGRESSION_METRICS.items():

        sign = 1 if higher_is_better else -1

        train_scores = sign * scores[f"train_{name}"]
        val_scores = sign * scores[f"test_{name}"]

        results.append({
            "metric": name,
            "train_mean": train_scores.mean(),
            "train_std": train_scores.std(ddof=1),
            "val_mean": val_scores.mean(),
            "val_std": val_scores.std(ddof=1),
        })

    return pd.DataFrame(results).set_index("metric")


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

REGRESSION_SCORERS = {
    name: make_scorer(metric, greater_is_better=higher_is_better)
    for name, (metric, higher_is_better) in REGRESSION_METRICS.items()
}


def train_final_model(name: str, base_pipeline: Pipeline, previous_params: dict, feature_fraction: float, X_train, y_train, splits, n_trials: int = 20, n_jobs: int = 2, random_state: int = 42, retune: bool = True) -> dict:
    """Optimize, evaluate, and fit the final regression pipeline."""

    if retune and n_trials < 1:
        raise ValueError("n_trials must be at least 1.")

    def build_candidate(params: dict) -> Pipeline:
        """Configure preprocessing, feature selection, and regression."""

        configured_pipeline = configure_pipeline(
            name,
            base_pipeline,
            params,
        )

        return build_feature_selection_pipeline(
            configured_pipeline,
            fraction=feature_fraction,
            random_state=random_state,
        )

    def objective(trial: optuna.Trial) -> float:
        """Minimize mean cross-validation RMSE."""

        params = suggest_joint_params(trial, name)
        candidate = build_candidate(params)

        scores = evaluate_cv(
            candidate,
            X_train,
            y_train,
            splits,
            n_jobs=n_jobs,
        )

        return float(-scores["test_score"].mean())

    process_start = perf_counter()
    best_params = previous_params.copy()
    study = None

    print(f"Selected model: {name}")
    print(f"Feature fraction: {feature_fraction:.0%}", flush=True)

    # Stage 1: Hyperparameter optimization.
    if retune:
        print("\n[1/3] Optimizing the final pipeline...", flush=True)

        study = optuna.create_study(
            study_name=f"final_{name}",
            direction="minimize",
            sampler=TPESampler(seed=random_state),
        )

        # Evaluate the previously discovered configuration first.
        study.enqueue_trial(best_params)

        study.optimize(
            objective,
            n_trials=n_trials,
            n_jobs=1,
            show_progress_bar=True,
        )

        best_params = study.best_params.copy()

        print("Optimization completed successfully.", flush=True)

    else:
        print("\n[1/3] Reusing previously optimized parameters.", flush=True)

    final_pipeline = build_candidate(best_params)

    # Stage 2: Comprehensive cross-validation evaluation.
    print("\n[2/3] Evaluating the final configuration...", flush=True)

    scores = evaluate_cv(
        final_pipeline,
        X_train,
        y_train,
        splits,
        n_jobs=n_jobs,
        return_train_score=True,
        scoring=REGRESSION_SCORERS,
    )

    cv_metrics = summarize_cv_metrics(scores)

    print("\nCross-validation results:")
    print(cv_metrics.round(4).to_string())

    # Stage 3: Fit on the complete training dataset.
    print("\n[3/3] Fitting on the entire training dataset...", flush=True)

    fit_start = perf_counter()

    final_pipeline.fit(X_train, y_train)

    fit_seconds = perf_counter() - fit_start

    # Retrieve the actual features used by the fitted regressor.
    transformed_sample = final_pipeline[:-1].transform(
        X_train.iloc[:1]
    )

    selected_features = transformed_sample.columns.tolist()

    total_seconds = perf_counter() - process_start

    print(
        f"\nFinal model training completed successfully.\n"
        f"Selected features: {len(selected_features)}\n"
        f"Final fitting time: {fit_seconds:.2f}s\n"
        f"Total execution time: {total_seconds / 60:.2f} minutes",
        flush=True,
    )

    return {
        "model": name,
        "pipeline": final_pipeline,
        "study": study,
        "best_params": best_params,
        "feature_fraction": feature_fraction,
        "selected_features": selected_features,
        "cv_metrics": cv_metrics,
        "mean_cv_fit_seconds": scores["fit_time"].mean(),
        "fit_seconds": fit_seconds,
        "total_seconds": total_seconds,
    }


def build_pca_transformer(explained_variance: float = 0.95) -> PCA:
    """Create a PCA transformer with automatic component selection."""

    if not 0 < explained_variance < 1:
        raise ValueError("Explained variance must be between 0 and 1.")

    return PCA(
        n_components=explained_variance,
        svd_solver="full",
        whiten=False,
    ).set_output(transform="pandas")


# model factory
def build_pca_models(preprocessor_scaled, optimized_params: dict, explained_variance: float = 0.95, random_state: int = 42) -> dict[str, Pipeline]:
    """Build PCA regression pipelines using previously optimized parameters."""

    regressors = {
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            random_state=random_state,
            early_stopping=False,
        ),

        "XGBRegressor": XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1,
        ),

        "RandomForestRegressor": RandomForestRegressor(
            random_state=random_state,
            n_jobs=-1,
        ),
    }

    models = {}

    for name, regressor in regressors.items():
        params = {
            key: value
            for key, value in optimized_params[name].items()
            if key != "n_clusters"
        }

        if not params:
            raise ValueError(f"Insert optimized parameters for {name}.")

        regressor.set_params(**params)

        models[name] = make_pipeline(
            clone(preprocessor_scaled),
            build_pca_transformer(explained_variance),
            regressor,
        )

    return models


def suggest_pca_model_params(trial: optuna.Trial, name: str) -> dict:
    """Suggest estimator hyperparameters for PCA-based regression."""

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
            "max_depth": trial.suggest_categorical(
                "max_depth", [None, 8, 12, 16, 20, 24, 32]
            ),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 12),
            "max_features": trial.suggest_float("max_features", 0.45, 1.0),
            "max_samples": trial.suggest_float("max_samples", 0.65, 1.0),
        }

    raise ValueError(f"Unsupported model: {name}")


def configure_pca_pipeline(base_pipeline: Pipeline, params: dict) -> Pipeline:
    """Clone a PCA pipeline and configure its regressor."""

    pipeline = clone(base_pipeline)
    prefix = pipeline.steps[-1][0] + "__"

    pipeline.set_params(**{
        prefix + key: value
        for key, value in params.items()
    })

    return pipeline


def tune_pca_model(name: str, base_pipeline: Pipeline, previous_params: dict, baseline_rmse: float, X, y, splits, n_trials: int = 30, n_jobs: int = 2, random_state: int = 42) -> dict:
    """Optimize and evaluate a PCA regression pipeline without final fitting."""

    def objective(trial: optuna.Trial) -> float:
        params = suggest_pca_model_params(trial, name)

        candidate = configure_pca_pipeline(
            base_pipeline,
            params,
        )

        scores = evaluate_cv(
            candidate,
            X,
            y,
            splits,
            n_jobs=n_jobs,
        )

        return float(-scores["test_score"].mean())

    start = perf_counter()

    previous_params = {
        key: value
        for key, value in previous_params.items()
        if key != "n_clusters"
    }

    print(
        f"\nOptimizing PCA + {name}\n"
        f"Trials: {n_trials} | Folds: {len(splits)}\n"
        f"Baseline RMSE: ${baseline_rmse:,.2f}",
        flush=True,
    )

    study = optuna.create_study(
        study_name=f"pca_{name}",
        direction="minimize",
        sampler=TPESampler(seed=random_state),
    )

    # Reconsider previously optimized hyperparameters first.
    study.enqueue_trial(previous_params)

    study.optimize(
        objective,
        n_trials=n_trials,
        n_jobs=1,
        show_progress_bar=True,
    )

    tuning_seconds = perf_counter() - start

    # Retain the previous configuration if optimization fails to improve it.
    if study.best_value < baseline_rmse:

        best_params = {
            **previous_params,
            **study.best_params,
        }

        best_pipeline = configure_pca_pipeline(
            base_pipeline,
            best_params,
        )

        print("\nOptimization improved validation RMSE.", flush=True)

    else:
        best_params = previous_params.copy()
        best_pipeline = clone(base_pipeline)

        print(
            "\nNo improvement found. Retaining the previous configuration.",
            flush=True,
        )

    print("\nEvaluating the selected configuration...", flush=True)

    result, metrics = evaluate_pca_model(
        name,
        best_pipeline,
        X,
        y,
        splits,
        n_jobs=n_jobs,
    )

    result["baseline_val_rmse"] = baseline_rmse

    result["improvement_pct"] = (
        1 - result["mean_val_rmse"] / baseline_rmse
    ) * 100

    result["tuning_seconds"] = tuning_seconds
    result["total_seconds"] = perf_counter() - start

    print("\nPCA model optimization completed successfully.", flush=True)

    return {
        "model": name,
        "pipeline": best_pipeline,
        "best_params": best_params,
        "study": study,
        "cv_metrics": metrics,
        "result": result,
    }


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


def evaluate_cv(estimator: Pipeline, X, y, splits, n_jobs: int = 2, return_train_score: bool = False, return_estimator: bool = False, scoring="neg_root_mean_squared_error") -> dict:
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
            scoring=scoring,
            return_train_score=return_train_score,
            return_estimator=return_estimator,
            n_jobs=n_jobs,
            error_score="raise",
        )


def evaluate_feature_selection(models: dict[str, Pipeline], X_train, y_train, splits, fractions: tuple = (1.0, 0.9, 0.75, 0.5), n_jobs: int = 2, random_state: int = 42) -> tuple[dict, pd.DataFrame]:
    """Compare feature-selection configurations using cross-validation."""

    candidates = {}
    results = []

    total = len(models) * len(fractions)
    completed = 0
    start = perf_counter()

    for name, model in models.items():

        print(f"\nEvaluating {name}", flush=True)

        for fraction in fractions:

            completed += 1

            print(
                f"[{completed}/{total}] "
                f"Retaining {fraction:.0%} of features...",
                flush=True,
            )

            pipeline = build_feature_selection_pipeline(
                model,
                fraction=fraction,
                random_state=random_state,
            )

            scores = evaluate_cv(
                pipeline,
                X_train,
                y_train,
                splits,
                n_jobs=n_jobs,
                return_train_score=True,
                return_estimator=True,
            )

            train_rmse = -scores["train_score"]
            val_rmse = -scores["test_score"]

            feature_counts = [
                estimator.steps[-1][1].n_features_in_
                for estimator in scores["estimator"]
            ]

            result = {
                "model": name,
                "feature_fraction": fraction,
                "mean_n_features": np.mean(feature_counts),
                "mean_train_rmse": train_rmse.mean(),
                "mean_val_rmse": val_rmse.mean(),
                "std_val_rmse": val_rmse.std(ddof=1),
                "rmse_gap": val_rmse.mean() - train_rmse.mean(),
                "mean_fit_seconds": scores["fit_time"].mean(),
            }

            candidates[(name, fraction)] = pipeline
            results.append(result)

            print(
                f"  Features: {result['mean_n_features']:.1f} | "
                f"Validation RMSE: ${result['mean_val_rmse']:,.2f}",
                flush=True,
            )

    results_df = (
        pd.DataFrame(results)
        .sort_values("mean_val_rmse")
        .reset_index(drop=True)
    )

    print(
        f"\nFeature selection completed successfully.\n"
        f"Configurations evaluated: {completed}/{total}\n"
        f"Total time: {(perf_counter() - start) / 60:.2f} minutes",
        flush=True,
    )

    return candidates, results_df


# reusable PCA evaluation function
def evaluate_pca_model(name: str, pipeline: Pipeline, X, y, splits, n_jobs: int = 2) -> tuple[dict, pd.DataFrame]:
    """Evaluate regression performance and PCA dimensionality."""

    scores = evaluate_cv(
        pipeline,
        X,
        y,
        splits,
        n_jobs=n_jobs,
        return_train_score=True,
        return_estimator=True,
        scoring=REGRESSION_SCORERS,
    )

    metrics = summarize_cv_metrics(scores)

    pca_estimators = [
        estimator.named_steps["pca"]
        for estimator in scores["estimator"]
    ]

    result = {
        "model": name,
        "mean_original_features": np.mean([
            pca.n_features_in_
            for pca in pca_estimators
        ]),
        "mean_pca_components": np.mean([
            pca.n_components_
            for pca in pca_estimators
        ]),
        "mean_explained_variance": np.mean([
            pca.explained_variance_ratio_.sum()
            for pca in pca_estimators
        ]),
        "mean_train_rmse": metrics.loc["RMSE", "train_mean"],
        "mean_val_rmse": metrics.loc["RMSE", "val_mean"],
        "std_val_rmse": metrics.loc["RMSE", "val_std"],
        "rmse_gap": (
            metrics.loc["RMSE", "val_mean"]
            - metrics.loc["RMSE", "train_mean"]
        ),
        "mean_val_mse": metrics.loc["MSE", "val_mean"],
        "mean_val_mae": metrics.loc["MAE", "val_mean"],
        "mean_val_medae": metrics.loc["MedAE", "val_mean"],
        "mean_val_mape": metrics.loc["MAPE", "val_mean"],
        "mean_val_r2": metrics.loc["R2", "val_mean"],
        "mean_val_explained_variance": metrics.loc[
            "Explained variance", "val_mean"
        ],
        "mean_fit_seconds": scores["fit_time"].mean(),
    }

    return result, metrics


def style_pca_results(results: pd.DataFrame):
    """Format PCA regression comparison results."""

    formats = {
        column: "${:,.2f}"
        for column in results.columns
        if any(metric in column for metric in ("rmse", "mae", "medae"))
    }

    formats.update({
        "mean_val_mse": "{:,.2f}",
        "mean_original_features": "{:.1f}",
        "mean_pca_components": "{:.1f}",
        "mean_explained_variance": "{:.2%}",
        "mean_val_mape": "{:.2%}",
        "mean_val_r2": "{:.4f}",
        "mean_val_explained_variance": "{:.4f}",
        "mean_fit_seconds": "{:.2f}",
    })

    return (
        results.style
        .format(formats)
        .background_gradient(
            subset=["mean_val_rmse"],
            cmap="RdYlGn_r",
        )
    )


def evaluate_pca_models(models: dict[str, Pipeline], X, y, splits, n_jobs: int = 2) -> tuple[pd.DataFrame, dict]:
    """Compare PCA regression models using identical CV splits."""

    results = []
    detailed_metrics = {}
    total = len(models)
    start = perf_counter()

    for index, (name, pipeline) in enumerate(models.items(), start=1):

        print(f"\n[{index}/{total}] Evaluating PCA + {name}...", flush=True)

        result, metrics = evaluate_pca_model(
            name,
            pipeline,
            X,
            y,
            splits,
            n_jobs=n_jobs,
        )

        results.append(result)
        detailed_metrics[name] = metrics

        print(
            f"Original features: {result['mean_original_features']:.1f}\n"
            f"PCA components: {result['mean_pca_components']:.1f}\n"
            f"Explained variance: {result['mean_explained_variance']:.2%}\n"
            f"Validation RMSE: ${result['mean_val_rmse']:,.2f}",
            flush=True,
        )

        display(metrics.round(4))

        print(f"{name} evaluation completed successfully.", flush=True)

    results_df = (
        pd.DataFrame(results)
        .sort_values("mean_val_rmse")
        .reset_index(drop=True)
    )

    print(
        f"\nAll PCA models evaluated successfully.\n"
        f"Total execution time: {perf_counter() - start:.2f}s",
        flush=True,
    )

    return results_df, detailed_metrics


def compare_final_models(selection_metrics: pd.DataFrame, extraction_metrics: pd.DataFrame) -> pd.DataFrame:
    """Compare feature-selection and feature-extraction CV performance."""

    comparison = pd.DataFrame({
        "selection_train": selection_metrics["train_mean"],
        "selection_val": selection_metrics["val_mean"],
        "selection_val_std": selection_metrics["val_std"],
        "extraction_train": extraction_metrics["train_mean"],
        "extraction_val": extraction_metrics["val_mean"],
        "extraction_val_std": extraction_metrics["val_std"],
    })

    direction = pd.Series({
        "MSE": -1,
        "RMSE": -1,
        "MAE": -1,
        "MedAE": -1,
        "MAPE": -1,
        "R2": 1,
        "Explained variance": 1,
    })

    improvement = (
        comparison["extraction_val"]
        - comparison["selection_val"]
    ) * direction

    comparison["better_method"] = np.select(
        [
            np.isclose(improvement, 0),
            improvement > 0,
        ],
        [
            "Tie",
            "Feature extraction",
        ],
        default="Feature selection",
    )

    return comparison
