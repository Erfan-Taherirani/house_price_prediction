
"""Utilities for saving and loading fitted preprocessing pipelines."""

from pathlib import Path

import joblib
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted


DEFAULT_PATH = Path("../artifacts/housing_preprocessor.joblib")


def save_preprocessor(
    preprocessor: Pipeline,
    path: str | Path = DEFAULT_PATH
) -> Path:
    """Save a fitted preprocessor with version metadata."""
    check_is_fitted(preprocessor)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "preprocessor": preprocessor,
        "sklearn_version": sklearn.__version__,
        "feature_names": preprocessor.get_feature_names_out().tolist()
    }

    joblib.dump(artifact, path, compress=3)
    return path


def load_preprocessor(
    path: str | Path = DEFAULT_PATH
) -> Pipeline:
    """Load a trusted preprocessor and verify its scikit-learn version."""
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Preprocessor not found: {path}")

    artifact = joblib.load(path)

    saved_version = artifact["sklearn_version"]
    if saved_version != sklearn.__version__:
        raise RuntimeError(
            f"scikit-learn version mismatch: "
            f"saved={saved_version}, current={sklearn.__version__}"
        )

    preprocessor = artifact["preprocessor"]
    check_is_fitted(preprocessor)

    return preprocessor
