# California Housing --- Data Preprocessing Pipeline

## Table of Contents

- [California Housing --- Data Preprocessing Pipeline](#california-housing-----data-preprocessing-pipeline)
  - [Table of Contents](#table-of-contents)
  - [1. Overview](#1-overview)
  - [Final output                        26 model-ready numerical features](#final-output------------------------26-model-ready-numerical-features)
  - [2. Input Data and Schema Validation](#2-input-data-and-schema-validation)
    - [2.1 Input Features](#21-input-features)
    - [2.2 HousingSchemaValidator](#22-housingschemavalidator)
  - [3. Feature Transformation](#3-feature-transformation)
    - [3.1 Ratio Feature Engineering](#31-ratio-feature-engineering)
    - [3.2 Log Transformation](#32-log-transformation)
    - [3.3 Housing Age RBF Transformation](#33-housing-age-rbf-transformation)
    - [3.4 Geographical Cluster Similarity](#34-geographical-cluster-similarity)
    - [3.5 Ocean Proximity Encoding](#35-ocean-proximity-encoding)
    - [3.6 Original Housing Age](#36-original-housing-age)
  - [4. Preprocessing Architecture](#4-preprocessing-architecture)
  - [5. Output Features](#5-output-features)
  - [6. Fitting and Inference](#6-fitting-and-inference)
  - [7. Design Considerations and Limitations](#7-design-considerations-and-limitations)
  - [8. References](#8-references)

------------------------------------------------------------------------

## 1. Overview

The preprocessing pipeline prepares the California Housing dataset for
machine learning by validating the input schema, handling missing
values, engineering informative features, transforming skewed
distributions, encoding categorical variables, and scaling numerical
features.

The pipeline consists of two main components:

1.  **`HousingSchemaValidator`:** A custom transformer responsible for
    validating the input data and enforcing the expected feature schema.
2.  **`ColumnsTransformer`:** A feature transformation component
    containing eight parallel pipelines, each responsible for a specific
    group of transformations.

The original dataset contains nine predictor features and one target
variable, `median_house_value`. After preprocessing, the nine predictors
are transformed into **26 numerical features**.

  -----------------------------------------------------------------------
  Component                           Responsibility
  ----------------------------------- -----------------------------------
  `HousingSchemaValidator`            Input validation and schema
                                      enforcement

  `ColumnsTransformer`                Imputation, feature engineering,
                                      encoding, and scaling

  Final output                        26 model-ready numerical features
  -----------------------------------------------------------------------

The target variable, `median_house_value`, is kept separate from the
preprocessing inputs and is used only as the prediction target during
model training and evaluation.

## 2. Input Data and Schema Validation

### 2.1 Input Features

The preprocessing pipeline receives the following nine predictor
features:

  -----------------------------------------------------------------------
  Feature                 Description             Data type
  ----------------------- ----------------------- -----------------------
  `longitude`             Geographic longitude of Numerical
                          the district            

  `latitude`              Geographic latitude of  Numerical
                          the district            

  `housing_median_age`    Median age of houses in Numerical
                          the district            

  `total_rooms`           Total number of rooms   Numerical
                          in the district         

  `total_bedrooms`        Total number of         Numerical
                          bedrooms in the         
                          district                

  `population`            Total population of the Numerical
                          district                

  `households`            Total number of         Numerical
                          households in the       
                          district                

  `median_income`         Median household income Numerical
                          measure                 

  `ocean_proximity`       Geographic proximity    Categorical
                          category relative to    
                          the ocean               
  -----------------------------------------------------------------------

**Observation unit:** Each observation represents a California census
district/block group rather than an individual residential property.
Consequently, the features describe aggregated district-level
characteristics.

### 2.2 HousingSchemaValidator

`HousingSchemaValidator` is a custom transformer implemented to validate
incoming data before any preprocessing operations take place.

Its primary purpose is to ensure that the input data follows the
expected schema and contains valid feature types and values.

The validator performs the following checks:

  -----------------------------------------------------------------------
  Validation                          Expected behavior
  ----------------------------------- -----------------------------------
  Input type                          Requires a pandas DataFrame

  Required columns                    Ensures that all nine expected
                                      predictors are present

  Unexpected columns                  Rejects additional columns,
                                      including an accidentally supplied
                                      target

  Duplicate columns                   Rejects duplicated feature names

  Column ordering                     Reorders columns to match the
                                      predefined feature schema

  Numerical data types                Rejects incompatible and Boolean
                                      data types

  Infinite values                     Rejects positive and negative
                                      infinity

  Missing numerical values            Allows missing values for
                                      subsequent imputation

  Categorical feature                 Requires string or categorical
                                      values while allowing missing
                                      entries
  -----------------------------------------------------------------------

The validator does not perform feature engineering or imputation.
Instead, it establishes a consistent input structure and prevents
invalid data from propagating through the subsequent transformations.

## 3. Feature Transformation

After validation, the data enters `ColumnsTransformer`, which applies
eight independent transformation pipelines.

Each pipeline operates on its designated input features and produces a
specific group of output features.

### 3.1 Ratio Feature Engineering

Three pipelines are dedicated to extracting relationships between the
original numerical features.

Each pipeline follows the same sequence:

1.  `SimpleImputer(strategy="median")` replaces missing values using the
    median of each input feature.
2.  `safe_ratio` calculates the corresponding ratio while handling
    invalid denominators.
3.  `StandardScaler` standardizes the resulting feature.

The three engineered features are:

  -------------------------------------------------------------------------------------------------------------
  Pipeline                 Input features      Calculation                      Output
  ------------------------ ------------------- -------------------------------- -------------------------------
  `bedrooms_per_room`      `total_bedrooms`,   `total_bedrooms / total_rooms`   `bedrooms_per_room__ratio`
                           `total_rooms`                                        

  `people_per_room`        `population`,       `population / total_rooms`       `people_per_room__ratio`
                           `total_rooms`                                        

  `people_per_household`   `population`,       `population / households`        `people_per_household__ratio`
                           `households`                                         
  -------------------------------------------------------------------------------------------------------------

These ratios capture relationships that cannot be represented adequately
by absolute counts alone.

-   **Bedrooms per room:** Represents the proportion of rooms that are
    bedrooms and provides information about housing composition.
-   **People per room:** Describes population density relative to the
    available rooms.
-   **People per household:** Estimates the average household size
    within a district.

The `safe_ratio` transformer prevents invalid calculations by rejecting
zero or negative denominators.

### 3.2 Log Transformation

The `log` pipeline transforms five numerical features:

-   `total_rooms`
-   `total_bedrooms`
-   `population`
-   `households`
-   `median_income`

The transformation sequence consists of median imputation, logarithmic
transformation using the custom `safe_log1p` function transformer, and
standardization using `StandardScaler`.

The logarithmic transformation is defined as:

\[ x' = `\log`{=tex}(1+x) \]

`safe_log1p` applies this transformation while rejecting negative input
values.

**Purpose:** Several numerical features in the California Housing
dataset have right-skewed distributions. Logarithmic transformation
compresses large values, reduces the influence of extreme magnitudes,
and can make relationships between predictors and the target easier for
machine learning algorithms to capture.

The pipeline produces five features:

-   `log__total_rooms`
-   `log__total_bedrooms`
-   `log__population`
-   `log__households`
-   `log__median_income`

### 3.3 Housing Age RBF Transformation

The `age_rbf` pipeline captures nonlinear relationships between housing
age and the target by measuring similarity to two predefined reference
ages.

The pipeline receives `housing_median_age` and applies:

1.  `SimpleImputer(strategy="median")`
2.  `rbf_kernel`, a custom function transformer
3.  `StandardScaler`

The RBF transformation calculates similarity between the observed
housing age and two reference values: 16 and 35.

The mathematical formulation is:

\[ `\operatorname{RBF}`{=tex}(a,c) =
`\exp`{=tex}`\left`{=tex}(-`\gamma`{=tex}(a-c)\^2`\right`{=tex}) \]

where:

-   \(a\) is the observed median housing age.
-   \(c\) is the reference age (16 or 35).
-   (`\gamma`{=tex}) controls how quickly similarity decreases as the
    distance from the reference age increases.

The implementation uses (`\gamma=0.1`{=tex}).

Two features are generated:

-   `age_rbf__age_similarity_16`
-   `age_rbf__age_similarity_35`

These features allow the model to capture localized age-related patterns
instead of relying exclusively on a linear relationship between housing
age and house value.

### 3.4 Geographical Cluster Similarity

The `cluster_similarity` pipeline extracts geographical information from
the `longitude` and `latitude` features using a custom transformer named
`ClusterSimilarity`.

Its transformation sequence consists of:

1.  `SimpleImputer(strategy="median")`
2.  `ClusterSimilarity`
3.  `StandardScaler`

The `ClusterSimilarity` transformer uses K-Means clustering to identify
ten geographical cluster centers from the training coordinates.

The clustering configuration uses:

  Parameter                                Value
  -------------------------------------- -------
  Number of clusters (`n_clusters`)           10
  Number of initializations (`n_init`)        10
  Random state                                42
  Similarity kernel                          RBF

After fitting K-Means, the transformer calculates the similarity of each
observation to the ten learned cluster centers.

For an observation (p) and a cluster center (`\mu`{=tex}\_k), the
similarity is calculated as:

\[ S_k(p)= `\exp`{=tex}`\left`{=tex}(
-`\gamma`{=tex}\_{`\text{geo}`{=tex}}
`\left`{=tex}\|p-`\mu`{=tex}\_k`\right`{=tex}\|\^2 `\right`{=tex}) \]

where:

-   \(p\) represents the geographical coordinates of an observation.
-   (`\mu`{=tex}\_k) represents the center of cluster (k).
-   (`\gamma`{=tex}\_{`\text{geo}`{=tex}}=0.1) controls the similarity
    decay.

The output consists of ten continuous similarity features:

-   `cluster_similarity__cluster_0_similarity`
-   `cluster_similarity__cluster_1_similarity`
-   `cluster_similarity__cluster_2_similarity`
-   `cluster_similarity__cluster_3_similarity`
-   `cluster_similarity__cluster_4_similarity`
-   `cluster_similarity__cluster_5_similarity`
-   `cluster_similarity__cluster_6_similarity`
-   `cluster_similarity__cluster_7_similarity`
-   `cluster_similarity__cluster_8_similarity`
-   `cluster_similarity__cluster_9_similarity`

**Purpose:** Geographic coordinates can contain valuable information
about housing markets. However, raw latitude and longitude may not
adequately represent geographical patterns. Cluster similarity provides
a more flexible representation by expressing each district's proximity
to learned geographical centers.

The clustering process is fitted using training coordinates only. The
target variable is not used to determine the cluster centers.

The distances in this implementation are Euclidean distances in
latitude/longitude coordinate space, rather than geodesic distances.

### 3.5 Ocean Proximity Encoding

The `ocean` pipeline transforms the categorical feature
`ocean_proximity` into numerical indicator features.

Its transformation sequence consists of:

1.  `SimpleImputer(strategy="most_frequent")` replaces missing
    categorical values with the most frequent category.
2.  `OneHotEncoder` creates a separate binary feature for each category.
3.  `float_to_int` converts the resulting floating-point indicator
    features into integer values.

The expected categories are:

-   `<1H OCEAN`
-   `INLAND`
-   `ISLAND`
-   `NEAR BAY`
-   `NEAR OCEAN`

One-hot encoding is appropriate because ocean proximity is a nominal
categorical variable. Its categories do not have a meaningful numerical
order.

The encoder uses `handle_unknown="ignore"`, allowing previously unseen
categories to be handled without changing the fitted output structure.

The resulting features are:

-   `ocean__ocean_proximity_<1H OCEAN`
-   `ocean__ocean_proximity_INLAND`
-   `ocean__ocean_proximity_ISLAND`
-   `ocean__ocean_proximity_NEAR BAY`
-   `ocean__ocean_proximity_NEAR OCEAN`

Each feature indicates whether an observation belongs to its
corresponding ocean-proximity category.

### 3.6 Original Housing Age

The `age_original` pipeline retains the original housing-age information
as an additional numerical feature.

It receives `housing_median_age` and applies:

1.  `SimpleImputer(strategy="median")`
2.  `StandardScaler`

The resulting feature is:

`age_original__housing_median_age`

Although the age feature is also used to generate the two RBF similarity
features, retaining its original numerical representation allows the
model to use both the overall age trend and localized age-related
patterns.

The feature is standardized rather than retained on its original
numerical scale.

## 4. Preprocessing Architecture

The overall architecture consists of sequential schema validation
followed by eight parallel transformation pipelines.

``` mermaid
flowchart TD
    A["Input DataFrame<br/>9 predictor features"] --> B["HousingSchemaValidator"]
    B --> C["ColumnsTransformer"]

    C --> D["Ratio Features<br/>3 features"]
    C --> E["Log Transformation<br/>5 features"]
    C --> F["Age RBF<br/>2 features"]
    C --> G["Cluster Similarity<br/>10 features"]
    C --> H["Ocean Encoding<br/>5 features"]
    C --> I["Original Age<br/>1 feature"]

    D --> J["26 Model-Ready Features"]
    E --> J
    F --> J
    G --> J
    H --> J
    I --> J
```

The eight branches and their output dimensions are summarized below.

  Pipeline                 Main operation                      Output features
  ------------------------ --------------------------------- -----------------
  `bedrooms_per_room`      Bedroom-to-room ratio                             1
  `people_per_room`        Population-to-room ratio                          1
  `people_per_household`   Population-to-household ratio                     1
  `log`                    Logarithmic transformation                        5
  `age_rbf`                Age similarity using RBF                          2
  `cluster_similarity`     Geographical cluster similarity                  10
  `ocean`                  One-hot encoding                                  5
  `age_original`           Imputation and standardization                    1
  **Total**                                                             **26**

All numerical branches apply `StandardScaler` after their respective
transformations. The ocean-proximity branch produces integer-valued
categorical indicators and does not require numerical standardization.

## 5. Output Features

The preprocessing pipeline transforms the original nine predictors into
the following 26 features.

    No. Output feature                               Feature group
  ----- -------------------------------------------- --------------------
      1 `bedrooms_per_room__ratio`                   Ratio
      2 `people_per_room__ratio`                     Ratio
      3 `people_per_household__ratio`                Ratio
      4 `log__total_rooms`                           Log
      5 `log__total_bedrooms`                        Log
      6 `log__population`                            Log
      7 `log__households`                            Log
      8 `log__median_income`                         Log
      9 `age_rbf__age_similarity_16`                 Age RBF
     10 `age_rbf__age_similarity_35`                 Age RBF
     11 `cluster_similarity__cluster_0_similarity`   Cluster similarity
     12 `cluster_similarity__cluster_1_similarity`   Cluster similarity
     13 `cluster_similarity__cluster_2_similarity`   Cluster similarity
     14 `cluster_similarity__cluster_3_similarity`   Cluster similarity
     15 `cluster_similarity__cluster_4_similarity`   Cluster similarity
     16 `cluster_similarity__cluster_5_similarity`   Cluster similarity
     17 `cluster_similarity__cluster_6_similarity`   Cluster similarity
     18 `cluster_similarity__cluster_7_similarity`   Cluster similarity
     19 `cluster_similarity__cluster_8_similarity`   Cluster similarity
     20 `cluster_similarity__cluster_9_similarity`   Cluster similarity
     21 `ocean__ocean_proximity_<1H OCEAN`           Categorical
     22 `ocean__ocean_proximity_INLAND`              Categorical
     23 `ocean__ocean_proximity_ISLAND`              Categorical
     24 `ocean__ocean_proximity_NEAR BAY`            Categorical
     25 `ocean__ocean_proximity_NEAR OCEAN`          Categorical
     26 `age_original__housing_median_age`           Original age

The output dimension is calculated as:

$3+5+2+10+5+1=\boxed{26}{=tex}$

The five categorical features assume that all five ocean-proximity
categories are present when fitting the encoder. The actual one-hot
output dimension depends on the categories observed during fitting.

The raw latitude, longitude, room counts, population, household counts,
income, and categorical input are not independently forwarded to the
final output. Their information is represented through the engineered
features. Housing age is retained through its separate standardized
representation.

## 6. Fitting and Inference

To prevent data leakage, all preprocessing components that learn
information from the data must be fitted using the training set only.

This includes:

-   Median and most-frequent imputation statistics.
-   StandardScaler means and standard deviations.
-   K-Means geographical cluster centers.
-   OneHotEncoder category definitions.

A typical preprocessing workflow is:

``` python
# Separate predictors and target
X = housing.drop(columns="median_house_value")
y = housing["median_house_value"]

# Fit the complete preprocessing pipeline on training data
preprocessor.fit(X_train)

# Transform training and test data
X_train_prepared = preprocessor.transform(X_train)
X_test_prepared = preprocessor.transform(X_test)

# Transform new observations without refitting
X_new_prepared = preprocessor.transform(X_new)
```

The `fit` operation learns the transformation parameters, while
`transform` applies the learned parameters to new observations.

During cross-validation, preprocessing should be included inside the
estimator pipeline so that imputation, scaling, clustering, and
categorical encoding are fitted independently within each training fold.

The fitted preprocessing pipeline should be persisted alongside the
model or as part of the complete model pipeline. This ensures that
inference uses the same learned transformations as training.

Custom transformers and functions must remain available through their
original importable Python modules when loading serialized artifacts.

## 7. Design Considerations and Limitations

Several considerations are important when interpreting the preprocessing
results:

-   **Historical data:** The California Housing dataset represents 1990
    census statistics. Its predictions should not be interpreted as
    current individual-property valuations.
-   **Aggregated observations:** Features describe census districts
    rather than individual houses.
-   **Feature engineering:** Ratio, logarithmic, RBF, and
    cluster-similarity transformations provide additional
    representations, but their predictive contribution must be evaluated
    using validation data.
-   **Geographical distances:** The cluster-similarity transformer uses
    Euclidean distances in latitude/longitude coordinates, which do not
    represent true geographical distances.
-   **Cluster configuration:** The number of clusters and similarity
    parameters influence the geographical representation and should be
    evaluated experimentally.
-   **Categorical consistency:** The number of one-hot features depends
    on the categories observed during fitting. An unseen category is
    ignored by the fitted encoder.
-   **Reproducibility:** Fitted preprocessing parameters must be reused
    during inference. Refitting on new observations can change the
    feature representation and introduce inconsistencies.

## 8. References

-   [Scikit-learn ---
    ColumnTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html)
-   [Scikit-learn --- Pipeline and Composite
    Estimators](https://scikit-learn.org/stable/modules/compose.html)
-   [Scikit-learn ---
    OneHotEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html)
-   [Scikit-learn --- RBF
    Kernel](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.rbf_kernel.html)
-   [Scikit-learn --- Model
    Persistence](https://scikit-learn.org/stable/model_persistence.html)
