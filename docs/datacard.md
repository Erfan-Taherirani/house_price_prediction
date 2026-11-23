# California Housing Prices

## Overview

This dataset describes California housing at the time of the 1990 U.S. Census. Each row represents a **census block group**. The supervised regression task is to predict `median_house_value`, the median home value for that group in 1990 dollars. A prediction therefore describes an area and cannot be interpreted as an appraisal of an individual home today.

## Shape and contents

The [project CSV](../data/raw/housing.csv) contains **20,640 rows × 10 columns**. Nine columns are predictors (eight numeric and one categorical), and one is the numeric target. All descriptions below refer to a single block group.

| Column | Description |
| --- | --- |
| `longitude` | East–west coordinate in decimal degrees. More negative values are farther west. |
| `latitude` | North–south coordinate in decimal degrees. Larger values are farther north. |
| `housing_median_age` | Median age of homes, in years. |
| `total_rooms` | Total number of rooms across housing units. |
| `total_bedrooms` | Total number of bedrooms across housing units. |
| `population` | Number of residents. |
| `households` | Number of households. People living together in one housing unit form one household. |
| `median_income` | Median household income in units of $10,000. For example, 3.5 represents about $35,000. |
| `median_house_value` | **Target.** Median home value in U.S. dollars. |
| `ocean_proximity` | Coastal location category recorded as `<1H OCEAN`, `INLAND`, `ISLAND`, `NEAR BAY`, or `NEAR OCEAN`. |

## Data quality

- **Missing bedrooms.** 207 rows have a blank `total_bedrooms` value.
- **Capped home values.** 965 rows share the maximum recorded target of $500,001. The data cannot distinguish values above this ceiling.

## Collection and acknowledgements

The U.S. Census Bureau collected the underlying data in the 1990 Census. The housing dataset summarizes those observations by block group. R. Kelley Pace and Ronald Barry used the data in their 1997 paper *Sparse Spatial Autoregressions*. [Research dataset and paper reference](https://www.dcc.fc.up.pt/~ltorgo/Regression/cal_housing.html)

Aurélien Géron used this teaching version in Chapter 2 of *Hands-On Machine Learning*. Cam Nugent shared it on Kaggle. [California Housing Prices on Kaggle](https://www.kaggle.com/datasets/camnugent/california-housing-prices)
