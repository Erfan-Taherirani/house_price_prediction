# California Housing — Modeling and Evaluation

This document describes the regression modeling workflow, from initial model comparison to hyperparameter optimization, feature selection, final evaluation, and deployment. The objective is to predict `median_house_value` for California census block groups using the 1990 housing dataset.

## Table of Contents

- [California Housing — Modeling and Evaluation](#california-housing--modeling-and-evaluation)
  - [Table of Contents](#table-of-contents)
  - [1. Modeling Overview](#1-modeling-overview)
  - [2. Evaluation Strategy](#2-evaluation-strategy)
    - [Primary metric: RMSE](#primary-metric-rmse)
    - [Cross-validation and generalization](#cross-validation-and-generalization)
  - [3. Baseline Comparison and Shortlisting](#3-baseline-comparison-and-shortlisting)
  - [4. Hyperparameter Optimization](#4-hyperparameter-optimization)
  - [5. Feature Selection and Model Selection](#5-feature-selection-and-model-selection)
    - [Feature-selection strategy](#feature-selection-strategy)
    - [Candidate comparison](#candidate-comparison)
    - [Final hyperparameter refinement](#final-hyperparameter-refinement)
  - [6. Feature Extraction Experiment](#6-feature-extraction-experiment)
  - [7. Final Model and Test Evaluation](#7-final-model-and-test-evaluation)
    - [Final model configuration](#final-model-configuration)
    - [Held-out test results](#held-out-test-results)
  - [8. Model Persistence and Inference](#8-model-persistence-and-inference)

## 1. Modeling Overview

A staged modeling strategy was adopted to allocate computational resources efficiently. A broad set of regressors was screened using cross-validation, followed by more intensive optimization and feature-engineering experiments on the strongest candidates.

| Stage | Candidates | Objective |
|---|---:|---|
| Initial model comparison | 11 | Establish baselines and identify promising models |
| Hyperparameter optimization | 6 | Improve validation RMSE |
| Feature selection and PCA experiments | 3 | Compare alternative feature representations |
| Final model | 1 | Refit and evaluate on unseen test data |

```mermaid
flowchart TD
    A[11 initial candidates] --> B[5-fold cross-validation]
    B --> C[6 shortlisted models]
    C --> D[Optuna optimization]
    D --> E[3 top models]
    E --> F[Feature selection]
    E --> G[PCA feature extraction]
    F --> H[Select and retune HGB]
    H --> I[Compare feature representations]
    G --> I
    I --> J[Final HGB with feature selection]
    J --> K[Refit on full training set]
    K --> L[Held-out test evaluation]
    L --> M[Persist fitted pipeline with Joblib]
```

The models use the project's schema-validation and feature-engineering pipeline, described in [Preprocessing](preprocessing.md).

## 2. Evaluation Strategy

### Primary metric: RMSE

Root Mean Squared Error (RMSE) was selected as the primary model-selection metric because it measures prediction error in the same units as the target (1990 USD) and penalizes large prediction errors more heavily than Mean Absolute Error (MAE).

$$
\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
$$

Unlike MAE, RMSE is not the arithmetic mean of absolute prediction errors. Its sensitivity to large residuals makes it useful when substantial estimation errors are particularly undesirable.

### Cross-validation and generalization

Five-fold cross-validation was used to compare models on the training data. The following statistics guided selection:

| Statistic | Interpretation |
|---|---|
| Mean training RMSE | Fit to the training folds; high error can indicate underfitting |
| Mean validation RMSE | Estimated predictive performance on unseen folds; lower is better |
| Validation RMSE standard deviation | Variation in performance across folds; lower suggests greater consistency |
| RMSE gap | Mean validation RMSE minus mean training RMSE; a large positive gap can indicate overfitting |

To prevent leakage, all learned preprocessing and feature-selection operations should be fitted within each training fold, with the held-out test set reserved for final evaluation. Fold variability is descriptive, not a confidence interval or a significance test.

## 3. Baseline Comparison and Shortlisting

Eleven regression configurations were considered initially:

| Model family | Candidates |
|---|---|
| Baseline | `DummyRegressor` |
| Linear regression | `LinearRegression` |
| Target transformation | `TransformedTargetRegressor` |
| Decision trees | `DecisionTreeRegressor` |
| Tree ensembles | `RandomForestRegressor`, `AdaBoostRegressor`, `GradientBoostingRegressor`, `HistGradientBoostingRegressor`, `XGBRegressor` |
| Kernel and distance-based models | `SVR`, `KNeighborsRegressor` |

`DummyRegressor` provides a reference for judging whether more sophisticated models learn useful predictive relationships. `TransformedTargetRegressor` is a wrapper that applies a target transformation around an underlying regressor rather than a standalone regression algorithm.

![Training and validation RMSE for the initial regression models](./figures/regression-model-comparison.webp)

*Figure 1. Initial regression model comparison using five-fold cross-validation. The chart displays ten configurations; a separate result for `TransformedTargetRegressor` is not shown.*

The six shortlisted models, ordered by mean validation RMSE at this stage, were:

1. `HistGradientBoostingRegressor`
2. `XGBRegressor`
3. `RandomForestRegressor`
4. `GradientBoostingRegressor`
5. `SVR`
6. `KNeighborsRegressor`

The tree-based ensembles showed competitive validation performance, although several exhibited a substantial training–validation gap. Restricting subsequent optimization to six models avoided spending additional computation on weaker candidates.

## 4. Hyperparameter Optimization

[Optuna](https://optuna.readthedocs.io/en/stable/) was used to optimize the six shortlisted models, minimizing cross-validation RMSE. The search covered estimator-specific hyperparameters and `n_clusters`, which controls the number of geographical similarity features generated by the custom `ClusterSimilarity` transformer.

The optimization stage took approximately **2.5 hours**. Tuning `n_clusters` jointly with model hyperparameters allowed the geographical feature representation to adapt to each estimator.

After optimization, three models advanced to the feature-representation experiments:

- `HistGradientBoostingRegressor`
- `RandomForestRegressor`
- `XGBRegressor`

The exact optimized hyperparameter values and trial counts are not reported here because they were not supplied with the experiment results.

## 5. Feature Selection and Model Selection

### Feature-selection strategy

Model-based feature selection was performed using scikit-learn's `SelectFromModel` with an `ExtraTreeRegressor` as the importance estimator. Using the same importance-estimation method across the three candidates provided a consistent approach to ranking the engineered features.

Four `feature_fraction` settings were evaluated through cross-validation: **0.50, 0.75, 0.90, and 1.00**. These represent the tested proportions of preprocessed features to retain; the exact retained count depends on the fitted feature width and selector configuration. Feature selection operates after preprocessing and preserves selected engineered features rather than projecting them into a new space.

### Candidate comparison

| Model | Feature fraction | Mean train RMSE | Mean validation RMSE | Validation SD | RMSE gap |
|---|---:|---:|---:|---:|---:|
| `XGBRegressor` | 1.00 | $15,800.94 | **$42,165.77** | $1,280.10 | $26,364.83 |
| **`HistGradientBoostingRegressor`** | **0.75** | $26,140.72 | $42,785.96 | **$929.42** | **$16,645.24** |
| `RandomForestRegressor` | 0.75 | $24,671.52 | $44,272.04 | $1,169.64 | $19,600.52 |

Although `XGBRegressor` achieved the lowest mean validation RMSE, `HistGradientBoostingRegressor` with `feature_fraction=0.75` was selected as the preferred candidate. Its validation RMSE was only $620.19 (1.47%) higher than XGBoost's, while it had a smaller training–validation gap and lower variation across folds. It also outperformed Random Forest on both mean validation RMSE and validation standard deviation.

This decision prioritized a balance between predictive error, consistency across folds, and feature efficiency rather than the lowest validation RMSE alone. The smaller gap does not, by itself, prove superior generalization over XGBoost.

### Final hyperparameter refinement

The selected HistGradientBoosting configuration was optimized again with Optuna and evaluated through cross-validation. The following table reports the resulting scores across folds; MAPE is expressed as a percentage.

| Metric | Training mean | Training SD | Validation mean | Validation SD |
|---|---:|---:|---:|---:|
| MSE (USD²) | 663,105,000 | 9,196,944 | 1,848,052,000 | 88,488,600 |
| RMSE (USD) | 25,750.33 | 178.23 | 42,979.06 | 1,031.91 |
| MAE (USD) | 16,947.96 | 99.47 | 27,304.65 | 320.66 |
| MedAE (USD) | 11,255.99 | 111.89 | 16,816.23 | 440.79 |
| MAPE | 9.60% | 0.07 pp | 14.93% | 0.59 pp |
| R² | 0.9505 | 0.0008 | 0.8619 | 0.0068 |
| Explained variance | 0.9505 | 0.0008 | 0.8620 | 0.0068 |

*SD = standard deviation; pp = percentage points. Values are rounded from the reported cross-validation results.*

The refinement produced a mean validation RMSE of $42,979.06, which is $193.10 higher than the earlier selected candidate. Thus, the second optimization did not improve the reported mean validation RMSE; the refined configuration was nevertheless the one retained for the final model.

## 6. Feature Extraction Experiment

As an alternative to selecting existing features, Principal Component Analysis (PCA) was evaluated after preprocessing. PCA projects the engineered inputs into a lower-dimensional space of components that capture variation in the data. Unlike `SelectFromModel`, it does not rank features using their relationship to the prediction target.

The three top regressors were evaluated with the PCA representation using cross-validation. `HistGradientBoostingRegressor` again achieved the best result within this experiment, with a mean validation RMSE of **$56,169.77**.

![Validation RMSE, MAE and MedAE for feature selection and PCA feature extraction](figures/feature-selection-vs-extraction.webp)

*Figure 2. Comparison of the feature-selection and PCA feature-extraction experiments. Lower values indicate better predictive performance.*

| Feature representation | Best estimator within the experiment | Mean validation RMSE |
|---|---|---:|
| Feature selection (refined configuration) | `HistGradientBoostingRegressor` | **$42,979.06** |
| PCA feature extraction | `HistGradientBoostingRegressor` | $56,169.77 |

Feature selection reduced validation RMSE by **$13,190.71 (23.48%)** relative to the PCA configuration. The supplied comparison also shows lower MAE and median absolute error for feature selection.

A possible explanation is that PCA prioritizes directions of high input variance, which do not necessarily contain the most predictive information for the target. The experiment establishes the advantage of feature selection for the tested configurations, not a universal advantage over PCA.

## 7. Final Model and Test Evaluation

### Final model configuration

| Component | Selected configuration |
|---|---|
| Estimator | `HistGradientBoostingRegressor` |
| Preprocessing | `HousingSchemaValidator` and `ColumnTransformer` |
| Geographical features | Optimized `ClusterSimilarity` configuration |
| Feature selection | `SelectFromModel` with `ExtraTreeRegressor` |
| Feature fraction | 0.75 |
| Hyperparameter optimization | Optuna |
| Primary metric | RMSE |

After model selection, the retained pipeline was fitted on the complete training dataset and evaluated on the previously unseen test set to estimate out-of-sample performance.

### Held-out test results

| Metric | Test score | Interpretation |
|---|---:|---|
| MSE | 1,631,476,000 USD² | Mean squared prediction error |
| **RMSE** | **$40,391.53** | Error magnitude with greater weight on large residuals |
| MAE | $26,351.69 | Mean absolute prediction error |
| MedAE | $16,668.23 | Median absolute prediction error |
| MAPE | 14.73% | Mean absolute percentage error |
| R² | 0.8748 | Proportion of target variation explained relative to a mean baseline |
| Explained variance | 0.8748 | Proportion of target variance captured |

The final model achieved a test RMSE of **$40,391.53** and an R² of **0.8748**, explaining approximately 87.48% of the variation in recorded median housing values relative to the mean baseline. Its test RMSE was lower than its mean cross-validation RMSE ($42,979.06), which is encouraging for generalization to this held-out sample. Performance on future or geographically different data is not guaranteed by this result.

## 8. Model Persistence and Inference

The fitted model was serialized with `joblib` and stored at:

```text
artifacts/models/final_model.joblib
```

The artifact contains the complete fitted prediction pipeline, so new observations can be passed as raw predictors without manually repeating preprocessing or feature selection.

```python
import joblib

model = joblib.load("artifacts/models/final_model.joblib")
predictions = model.predict(X_new)
```

`X_new` must be a pandas DataFrame satisfying the nine-feature input schema. The loaded pipeline is used by the Streamlit application to produce estimates of census block-group median home values.

For reproducible deployment, retain the original custom transformer modules and compatible Python dependency versions. Load only trusted serialized artifacts.
