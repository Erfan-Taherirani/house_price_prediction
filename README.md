![California House Price Prediction Banner](./docs/figures/california_house_price_prediction_banner)

# California House Price Prediction

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://erfan-taherirani-house-price-prediction-app-m8etzi.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An end-to-end machine learning project for estimating **median house values in California census block groups**, using housing data from the 1990 census. The project explores how data-driven pricing can support more accurate, efficient, and scalable real estate decisions with targeted expert oversight.

**Task:** Supervised regression · **Target:** `median_house_value` · **Final model:** `HistGradientBoostingRegressor` with model-based feature selection.

[Live Demo](#live-demo) · [Methodology](#methodology) · [Results](#model-performance) · [Project Structure](#project-structure) · [Getting Started](#getting-started) · [Documentation](#documentation) · [Contact](#contact)

## Live Demo

[**Launch the California Home Value Estimator**](https://erfan-taherirani-house-price-prediction-app-m8etzi.streamlit.app/)

The interactive web app is built with **Streamlit** and hosted on **Streamlit Community Cloud**. Enter a block group's housing, demographic, and geographic characteristics to receive an estimate, explore its location on a California map, and view the training-data distribution and held-out model performance.

> **App sleeping?** Streamlit may put inactive apps to sleep. If a sleep notice appears, click the blue wake-up button to restart the app. It may take a moment to become available.

Estimates represent historical block-group median values in 1990 USD, not current appraisals of individual homes.

![Demo App Image-1](./images/app_image_1.png)
![Demo App Image-1](./images/app_image_2.png)
![Demo App Image-1](./images/app_image_3.png)

## Methodology

| Stage | Approach |
| --- | --- |
| Problem framing | Model-assisted pricing with human oversight |
| Data exploration | Housing characteristics, distributions, and geographic patterns |
| Preprocessing | Custom schema validation, imputation, ratios, log and RBF transformations, K-means geographic similarities, and one-hot encoding |
| Model selection | 11 candidate configurations screened using 5-fold cross-validation; 6 shortlisted for tuning |
| Optimization | Optuna search over estimator and geographic clustering hyperparameters |
| Feature representation | Model-based feature selection compared with PCA on 3 leading regressors |
| Final model | HistGradientBoostingRegressor with `feature_fraction=0.75`, refitted on the full training set |
| Deployment | Complete fitted pipeline serialized with Joblib and served through Streamlit |

## Model Performance

Results on the previously unseen test set:

| Metric | Score |
| --- | ---: |
| **RMSE** | **$40,391.53** |
| MAE | $26,351.69 |
| Median absolute error | $16,668.23 |
| MAPE | 14.73% |
| R² | 0.8748 |

RMSE is the primary metric because large estimation errors are particularly undesirable. The final model achieved a test RMSE below the provisional business target of $53,850. In cross-validation, the selected feature-selection configuration also achieved **23.48% lower RMSE** than the best PCA configuration ($42,979.06 vs. $56,169.77).

See the [modeling documentation](docs/modeling.md) for the full comparison and evaluation figures.

## Project Structure

Key directories and files:

```text
house_price_prediction/
├── .vscode/                 # Editor settings
├── artifacts/               # Serialized preprocessors and models
│   ├── preprocessors/
│   └── models/              # final_model.joblib
├── data/                    # Housing data and geographic assets
│   ├── processed/           # Training and test CSV files
│   └── california-boundary.geojson
├── docs/                    # Project documentation
│   ├── business_question.md
│   ├── preprocessing.md
│   └── modeling.md
├── images/                  # Application image assets
├── notebooks/               # Analysis and modeling notebooks
├── src/                     # Reusable Python modules
├── utils/                   # Utility code
├── app.py                   # Streamlit application
├── test.ipynb               # Test notebook
├── requirements.txt         # Python dependencies
├── LICENSE
└── README.md
```

## Getting Started

Python 3.13 is the environment used for the cloud deployment. Run the following commands from a terminal:

### 1. Clone the repository and create an environment

```bash
git clone https://github.com/Erfan-Taherirani/house_price_prediction.git
cd house_price_prediction
python -m venv .venv
```

Activate the virtual environment:

- Linux, macOS or WSL: `source .venv/bin/activate`
- Windows PowerShell: `.\.venv\Scripts\Activate.ps1`

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Configure the Python import path

From the repository root, add the project directory to `PYTHONPATH` so Python can import the custom project modules:

**Linux, macOS or WSL:**

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

**Windows PowerShell:**

```powershell
$env:PYTHONPATH = "$($PWD.Path)" + $(if ($env:PYTHONPATH) { ";$env:PYTHONPATH" })
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL printed in your terminal (typically <http://localhost:8501>). The app loads the saved pipeline from `artifacts/models/final_model.joblib`; no retraining is required when the model artifact and supporting assets are present.

## Documentation

- [Business Problem and Project Framing](docs/business_question.md)
- [Data Preprocessing and Feature Engineering](docs/preprocessing.md)
- [Modeling, Optimization and Evaluation](docs/modeling.md)

**Technology stack:** Python, NumPy, pandas, scikit-learn, XGBoost, Optuna, Joblib, Jupyter and Streamlit.

## Contact

**Erfan Taherirani**

[Email](mailto:e.taherirani81@gmail.com) · [LinkedIn](https://www.linkedin.com/in/erfan-taherirani) · [GitHub](https://github.com/Erfan-Taherirani) · [Telegram (@www_ErfanT_ir)](https://t.me/www_ErfanT_ir)

Distributed under the [MIT License](LICENSE).
