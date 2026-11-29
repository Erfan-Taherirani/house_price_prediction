# California Housing — Preprocessing & Feature Data Card

**Status:** v1.0 · **Dataset:** 1990 California census housing districts · **Task:** predict `median_house_value`

## 1. Overview

The source dataset contains **10 columns**: **9 predictors** and **1 target** (`median_house_value`). The fitted preprocessor turns the 9 predictors into **26 model-ready features**, provided that the training data contains all five expected ocean-proximity categories and that `n_clusters=10`.

| Feature family | Output count | Purpose |
|---|---:|---|
| Household and room ratios | 3 | Capture density and housing composition |
| Log-transformed variables | 5 | Compress right-skewed magnitudes |
| Housing-age RBF similarities | 2 | Represent nonlinear age effects |
| Geographic cluster similarities | 10 | Encode proximity to learned location centers |
| Ocean-proximity one-hot indicators | 5* | Represent categorical coastal context |
| Original housing age | 1 | Retain age's untransformed numerical signal |
| **Total** | **26*** | |

\*One-hot output width is learned from training data, not hard-coded. If fewer than five categories are present during fitting, fewer than 26 features are produced. `median_house_value` is **never** included in the preprocessor inputs.

## 2. Input data card

**Observation unit:** A California census district/block group, **not an individual house**. Values summarize housing and residents in the district.

| Input field | Type | Meaning | Used for |
|---|---|---|---|
| `longitude` | Numeric | Geographic longitude | Cluster similarity |
| `latitude` | Numeric | Geographic latitude | Cluster similarity |
| `housing_median_age` | Numeric | Median housing age in the district | Age RBF; original age |
| `total_rooms` | Numeric | Total rooms | Log; two ratios |
| `total_bedrooms` | Numeric | Total bedrooms | Log; bedrooms/rooms ratio |
| `population` | Numeric | District population | Log; two ratios |
| `households` | Numeric | Number of households | Log; people/household ratio |
| `median_income` | Numeric | District median-income measure | Log |
| `ocean_proximity` | Categorical | Broad location category relative to ocean | One-hot encoding |
| `median_house_value` | Numeric target | Median house value for the district | **Prediction target only** |

**Input contract:** a pandas DataFrame with **exactly the nine predictor columns**. The target is separated before preprocessing; column order may vary, but missing, extra, or duplicate columns are not accepted.

## 3. Output feature data card

The names below follow `ColumnTransformer(verbose_feature_names_out=True)` and the project's custom feature naming functions.

| Group / output columns | Count | Computation and interpretation | Motivation |
|---|---:|---|---|
| `bedrooms_per_room__ratio` | 1 | `total_bedrooms / total_rooms` | Room composition: proportion of rooms that are bedrooms |
| `people_per_room__ratio` | 1 | `population / total_rooms` | Occupancy density per room |
| `people_per_household__ratio` | 1 | `population / households` | Approximate household size |
| `log__total_rooms`, `log__total_bedrooms`, `log__population`, `log__households`, `log__median_income` | 5 | `log(1 + x)` for each input | Reduce the influence of large magnitudes and expose nonlinear relationships |
| `age_rbf__age_similarity_16`, `age_rbf__age_similarity_35` | 2 | RBF similarity to ages 16 and 35 | Give models flexible age-related signals; centers are hypotheses to validate |
| `cluster_similarity__cluster_0_similarity` … `cluster_similarity__cluster_9_similarity` | 10 | RBF similarity to each fitted K-means geographic center | Encode geographic neighborhoods beyond raw coordinates |
| `ocean__ocean_proximity_<1H OCEAN`, `ocean__ocean_proximity_INLAND`, `ocean__ocean_proximity_ISLAND`, `ocean__ocean_proximity_NEAR BAY`, `ocean__ocean_proximity_NEAR OCEAN` | 5* | One binary indicator per fitted category | Represent non-ordinal ocean-proximity classes without assigning arbitrary numeric ranks |
| `age_original__housing_median_age` | 1 | Imputed original median age | Retain the global age trend alongside the localized RBF representations |

\*The five category names above reflect the conventional California housing dataset. The actual columns are determined by categories seen at fit time; inspect `preprocessor.get_feature_names_out()` for the authoritative list.

**Feature preservation:** raw `latitude`/`longitude`, raw room/population/income totals, and raw `ocean_proximity` are **not separately forwarded** to the model. They are represented through the engineered features listed above. Original housing age is explicitly retained.

## 4. Transformation sequence

The project uses a scikit-learn `Pipeline` containing a schema validator followed by a `ColumnTransformer`. Each numerical feature branch is fitted on the **training set only**.

### 4.1 Shared numeric preprocessing

1. Replace missing numerical values with the **training-set median** (`SimpleImputer(strategy="median", keep_empty_features=True)`).
2. Apply the branch-specific transformation, if any.
3. Apply `StandardScaler` **only when** `scale=True`.

The default numeric pipeline is *median imputation plus optional standardization*. It is used to retain `housing_median_age` in the `age_original` branch. Because the input schema is fixed and all inputs are explicitly assigned, `ColumnTransformer(remainder="drop")` does **not** currently create additional default features.

### 4.2 Ratio features (3)

Each ratio uses its own imputed numerator and denominator. `safe_ratio` rejects denominators that are zero or negative instead of silently producing invalid values.

- **Bedrooms per room:** `total_bedrooms / total_rooms` — housing composition.
- **People per room:** `population / total_rooms` — crowding or occupancy density.
- **People per household:** `population / households` — household size.

These features express meaningful relationships that absolute counts alone may obscure.

### 4.3 Log features (5)

Apply `log1p(x) = log(1 + x)` to `total_rooms`, `total_bedrooms`, `population`, `households`, and `median_income`, after median imputation. Unlike `log(x)`, `log1p` is defined at zero. `safe_log1p` deliberately rejects negative inputs.

**Why:** large positive values can dominate numerical ranges; log compression can make variation across smaller districts more visible. Whether this improves predictions must be checked by cross-validation.

### 4.4 Housing-age RBF features (2)

For median age `a` and anchor age `c`, calculate

\[
\operatorname{RBF}(a,c)=\exp\big(-\gamma_{age}(a-c)^2\big),
\quad c\in\{16,35\},\quad \gamma_{age}=0.1.
\]

Similarity is highest when a district's age is near an anchor. These two features allow a model to distinguish age neighborhoods without requiring a purely linear relationship. **16 and 35 are chosen anchors, not verified modes**; validate them against the training distribution and predictive results. The original age is also retained.

### 4.5 Geographic `ClusterSimilarity` features (10)

After median imputation of `latitude` and `longitude`:

1. Fit K-means to **training coordinates only** (`n_clusters=10`, `n_init=10`, `random_state=42`).
2. Save the 10 cluster centers as fitted transformer state.
3. For each observation coordinate `p` and center `\mu_k`, calculate

\[
\operatorname{similarity}_k(p)=\exp\big(-\gamma_{geo}\lVert p-\mu_k\rVert^2\big),
\quad \gamma_{geo}=0.1.
\]

**Why:** locations near similar geographic centers may share characteristics associated with housing values. The result is a **continuous similarity**, not a hard cluster label. Geographic distances here are Euclidean **in latitude/longitude degrees**; they are not geodesic distances. Cluster count and gamma are tunable, not proven optimal.

### 4.6 Ocean-proximity encoding (5*)

Missing `ocean_proximity` values are filled with the most frequent training category, then `OneHotEncoder(drop=None, handle_unknown="ignore", sparse_output=False)` creates one binary column per learned category. No baseline category is dropped.

**Why:** ocean proximity is nominal, not ordered. One-hot encoding avoids imposing artificial rank. When an unseen category arrives, all five learned ocean indicators are zero; the encoder does not refit or change output width. This behavior should be monitored because an unseen category has no separately learned meaning.

## 5. Optional scaling

One factory supports both alternatives: `make_preprocessor(scale=True)` and `make_preprocessor(scale=False)`.

| `scale` | Numeric processing | When to consider it |
|---|---|---|
| `True` | Median imputation → engineering → `StandardScaler` | Regularized linear models, SVMs, distance-sensitive estimators |
| `False` | Median imputation → engineering; **no** numeric scaling | Tree ensembles and comparisons where original engineered scales are preferred |

One-hot indicators are **not scaled**. With `scale=True`, the already-computed RBF similarities are standardized, so their output values no longer remain restricted to `[0, 1]`. Scaling does **not** change the K-means fit: geographic cluster centers are learned from imputed, unscaled coordinates.

## 6. Validation and failure behavior

`HousingSchemaValidator` executes before feature engineering and enforces:

| Validation rule | Expected behavior |
|---|---|
| Input is a pandas DataFrame | Reject other input types |
| Exactly nine required feature names, no duplicates | Reject missing, unexpected, or duplicate columns |
| Column order | Reorder to the canonical schema without mutating the input |
| Numeric predictor dtypes | Reject text and boolean dtypes; allow compatible integer/float types |
| Non-finite numeric values | Reject positive/negative infinity; allow missing values for imputation |
| `ocean_proximity` dtype/content | Require strings or categorical values; allow missing values |
| Invalid ratios or negative values in log inputs | Raise explicit errors in the corresponding transformer |
| New category at inference | Encode as all zeros in the ocean-proximity block |

The pipeline design also supports verification that **training and inference output feature names/order match** and that outputs contain only finite numeric values. These checks should be executed on the real train/test split; synthetic checks do not substitute for dataset-specific validation.

**Known edge case:** A training column containing only missing values can cause median imputation to use a placeholder (because `keep_empty_features=True`). Review all-missing columns before fitting; zero ratio denominators will still be rejected.

## 7. Reproducible training and inference

```python
# Split predictors and target before fitting preprocessing.
X = housing.drop(columns="median_house_value")
y = housing["median_house_value"]

# Use an already-created train/test split: X_train, X_test, y_train, y_test.
preprocessor = make_preprocessor(scale=True)
X_train_prepared = preprocessor.fit_transform(X_train)
X_test_prepared = preprocessor.transform(X_test)

assert X_train_prepared.columns.equals(X_test_prepared.columns)
assert X_train_prepared.shape[1] == 26  # Only when five ocean categories were learned.

# Fit once; never call fit/fit_transform on future production observations.
X_new_prepared = preprocessor.transform(X_new)
```

**Reproducibility controls**

- The schema is explicit; branch names and output feature names are stable for the **same fitted pipeline**.
- Imputation statistics, scaling parameters, ocean categories, and cluster centers are learned only from training data.
- K-means has a fixed random state; the same data, code, and environment support repeatable fitting.
- Model selection should use `Pipeline([("preprocessing", make_preprocessor(...)), ("model", estimator)])` during cross-validation to prevent preprocessing leakage between folds.
- Store custom classes and functions in an importable module (for example, `src/preprocessing.py`), not only in an interactive notebook.

### Persist and reload the fitted preprocessor

```python
from src.persistence import save_preprocessor, load_preprocessor

save_preprocessor(preprocessor)
restored_preprocessor = load_preprocessor()
X_new_prepared = restored_preprocessor.transform(X_new)
```

The saved artifact contains the **fitted** preprocessing state and metadata such as the scikit-learn version and feature names. Load only trusted `joblib` artifacts and use matching code/dependency versions. For deployment, prefer saving the **complete fitted model pipeline** (preprocessing plus predictor) as a single versioned artifact.

## 8. Limitations and next checks

- **26 features is a configuration-dependent count**, not an unconditional guarantee: 3 ratios + 5 logs + 2 age RBFs + 10 cluster similarities + 5 ocean indicators + 1 original age.
- **Engineered features are candidates, not proven improvements.** Use cross-validation and ablation studies to test whether each family improves out-of-sample performance.
- Geographic similarity depends on degree-based distances; a projected/geodesic approach may be more appropriate for geographic fidelity.
- A fixed input schema intentionally rejects newly added columns. A change to the source schema requires a reviewed code/model update and refitting.
- The 1990 census data represents historical district statistics; it is not a reliable stand-in for present-day individual-house valuations.

## 9. References

- [scikit-learn — ColumnTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html)
- [scikit-learn — Pipeline and composite estimators](https://scikit-learn.org/stable/modules/compose.html)
- [scikit-learn — OneHotEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html)
- [scikit-learn — RBF kernel](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.rbf_kernel.html)
- [scikit-learn — Model persistence and security](https://scikit-learn.org/stable/model_persistence.html)
