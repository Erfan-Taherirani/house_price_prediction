"""Streamlit demo for the California block-group housing model."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from threading import BoundedSemaphore

import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from threadpoolctl import ThreadpoolController

from src.preprocessing import FEATURE_COLUMNS


ROOT = Path(__file__).resolve().parent
if ROOT == "/mnt/d/Data Career/Repos/house_price_prediction":
    MODEL_PATH = ROOT / "artifacts" / "models" / "final_model.joblib"
    TEST_PATH = ROOT / "data" / "processed" / "housing_test.csv"
    TRAIN_PATH = ROOT / "data" / "processed" / "housing_train.csv"
    BOUNDARY_PATH = ROOT / "data" / "california-boundary.geojson"
    HERO_PATH = ROOT / "images" / "california-bungalow.webp"
else:
    ROOT = Path("./")
    MODEL_PATH = ROOT / "artifacts" / "models" / "final_model.joblib"
    TEST_PATH = ROOT / "data" / "processed" / "housing_test.csv"
    TRAIN_PATH = ROOT / "data" / "processed" / "housing_train.csv"
    BOUNDARY_PATH = ROOT / "data" / "california-boundary.geojson"
    HERO_PATH = ROOT / "images" / "california-bungalow.webp"

OCEAN_CATEGORIES = ("<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND")
LOGGER = logging.getLogger(__name__)


class PredictionService:
    """Share the fitted, read-only pipeline and bound the work across sessions."""

    def __init__(self, path: Path):
        self.model = joblib.load(path)
        workers = min(4, joblib.cpu_count())
        self.slots = BoundedSemaphore(2 * workers)
        # A single-row prediction doesn't need an OpenMP team inside each worker.
        native_pools = ThreadpoolController()
        self.pool = ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="housing",
            initializer=partial(native_pools.limit, limits=1, user_api="openmp"),
        )

    def predict(self, features: pd.DataFrame):
        if not self.slots.acquire(blocking=False):
            raise BlockingIOError("All prediction slots are occupied.")
        try:
            return self.pool.submit(self.model.predict, features).result()
        finally:
            self.slots.release()

    def close(self):
        self.pool.shutdown(wait=False)


@st.cache_resource(max_entries=1, on_release=PredictionService.close, show_spinner=False)
def load_service(model_revision: int) -> PredictionService:
    """The model file's modification time invalidates this cache on replacement."""
    return PredictionService(MODEL_PATH)


@st.cache_data(max_entries=1, show_spinner=False)
def evaluate_holdout(model_revision: int, test_revision: int, _service: PredictionService):
    """Cache performance for this particular model and test-file revision."""
    test = pd.read_csv(TEST_PATH)
    actual = test.pop("median_house_value")
    predicted = _service.predict(test)
    return (
        len(test),
        root_mean_squared_error(actual, predicted),
        mean_absolute_error(actual, predicted),
        r2_score(actual, predicted),
    )


def show_header():
    intro, photo = st.columns([1, 1.3], gap="large", vertical_alignment="center")
    with intro:
        st.title("California home value estimator")
        st.markdown(
            "Estimate a census block group’s **median home value in 1990 dollars** "
            "and see where it sits within California’s housing data."
        )
    photo.image(HERO_PATH, width="stretch")


@st.cache_data(max_entries=1, show_spinner=False)
def load_training_coordinates(file_revision: int) -> pd.DataFrame:
    return pd.read_csv(TRAIN_PATH, usecols=["longitude", "latitude"]).dropna()


@st.cache_data(max_entries=1, show_spinner=False)
def load_boundary(file_revision: int) -> dict:
    return json.loads(BOUNDARY_PATH.read_text(encoding="utf-8"))


def california_map(boundary: dict, profile: dict | None) -> dict:
    positions = {
        "longitude": {"field": "longitude", "type": "quantitative"},
        "latitude": {"field": "latitude", "type": "quantitative"},
    }
    cities = [
        {"name": "Sacramento", "longitude": -121.49, "latitude": 38.58},
        {"name": "San Francisco", "longitude": -122.42, "latitude": 37.77},
        {"name": "Fresno", "longitude": -119.79, "latitude": 36.74},
        {"name": "Los Angeles", "longitude": -118.24, "latitude": 34.05},
        {"name": "San Diego", "longitude": -117.16, "latitude": 32.72},
    ]
    layers = [
        {
            "data": {"values": [boundary]},
            "mark": {"type": "geoshape", "fill": "#d7e8d9", "stroke": "#577967", "strokeWidth": 1.3},
        },
        {
            "data": {"values": cities},
            "encoding": positions,
            "layer": [
                {"mark": {"type": "circle", "size": 20, "color": "#36564c", "opacity": 1}},
                {
                    "mark": {"type": "text", "align": "left", "dx": 6, "dy": -4, "fontSize": 11, "color": "#294a40"},
                    "encoding": {"text": {"field": "name", "type": "nominal"}},
                },
            ],
        },
    ]
    if profile is not None:
        point = {"longitude": profile["longitude"], "latitude": profile["latitude"]}
        layers.append({
            "data": {"values": [point]},
            "mark": {
                "type": "point", "shape": "diamond", "filled": True, "size": 210,
                "color": "#ac4229", "stroke": "white", "strokeWidth": 2, "opacity": 1,
            },
            "encoding": {
                **positions,
                "tooltip": [
                    {"field": "longitude", "type": "quantitative", "title": "Submitted longitude", "format": ".2f"},
                    {"field": "latitude", "type": "quantitative", "title": "Submitted latitude", "format": ".2f"},
                ],
            },
        })
    return {
        "height": 320, "background": "#f4f4ed",
        "projection": {"type": "mercator"}, "layer": layers,
        "config": {"view": {"stroke": None}}, "padding": {
            "top": 12,
            "bottom": 12,
            "left": 12,
            "right": 12,
        },
    }


def show_geography(profile: dict | None):
    location, distribution = st.columns(2, gap="medium")
    with location.container(border=True):
        st.subheader("California map")
        if profile is None:
            st.caption("Submit an estimate to mark its block group on the map.")
        else:
            st.caption(f"The diamond marks the submitted coordinates · {profile['latitude']:.2f}° N, {abs(profile['longitude']):.2f}° W.")
        try:
            boundary = load_boundary(BOUNDARY_PATH.stat().st_mtime_ns)
        except (OSError, ValueError):
            LOGGER.exception("Could not load the California boundary")
            st.warning("The map is unavailable. Check data/california-boundary.geojson.")
        else:
            st.vega_lite_chart(spec=california_map(boundary, profile), width="stretch", theme=None)
            st.caption("State outline · U.S. Census Bureau")

    with distribution.container(border=True):
        st.subheader("Training block groups")
        try:
            coordinates = load_training_coordinates(TRAIN_PATH.stat().st_mtime_ns)
        except (OSError, ValueError):
            LOGGER.exception("Could not load training coordinates")
            st.warning("The training scatter plot is unavailable. Check data/processed/housing_train.csv.")
            return
        st.caption(f"Each dot is one of {len(coordinates):,} training block groups. Darker areas contain more observations.")
        st.vega_lite_chart(
            coordinates,
            {
                "height": 320,
                "mark": {"type": "circle", "size": 16, "opacity": 0.16, "color": "#258475", "clip": True},
                "encoding": {
                    "x": {"field": "longitude", "type": "quantitative", "title": "Longitude (°)", "scale": {"zero": False}},
                    "y": {"field": "latitude", "type": "quantitative", "title": "Latitude (°)", "scale": {"zero": False}},
                },
            },
            width="stretch",
        )


def show_performance(service: PredictionService, model_revision: int):
    st.subheader("Held-out model performance")
    try:
        count, rmse, mae, r2 = evaluate_holdout(model_revision, TEST_PATH.stat().st_mtime_ns, service)
    except BlockingIOError:
        st.info("The model is busy. Test scores will load on the next submission.")
        return
    except Exception:
        LOGGER.exception("Could not evaluate the housing test set")
        st.warning("Test scores are unavailable. You can still submit a block group for an estimate.")
        return

    rmse_card, mae_card, r2_card = st.columns(3)
    rmse_card.metric(
        "RMSE", f"${rmse:,.0f}", border=True,
        help="Root mean squared error gives larger misses more weight.",
    )
    mae_card.metric(
        "MAE", f"${mae:,.0f}", border=True,
        help="Mean absolute error is the average dollar difference from the recorded median.",
    )
    r2_card.metric(
        "R²", f"{r2:.4f}", border=True,
        help="R-squared measures the share of variation in recorded medians explained by the model.",
    )
    st.caption(f"Measured across {count:,} held-out block groups. The error for any one group can be larger.")


def block_group_form():
    with st.form("block_group"):
        st.subheader("Block group profile")
        st.caption("Start with the prefilled census example or enter your own. Use totals for the whole block group.")

        # Prefill one complete held-out record. Income is displayed in dollars.
        west, north, age = st.columns(3, vertical_alignment="bottom")
        longitude = west.number_input("Longitude", -124.35, -114.31, -120.42, step=0.01)
        latitude = north.number_input("Latitude", 32.54, 41.95, 34.89, step=0.01)
        median_age = age.number_input("Median housing age (years)", 1, 52, 24, help="The highest age recorded in the census data is 52.")

        rooms, bedrooms, residents = st.columns(3)
        total_rooms = rooms.number_input("Total rooms", min_value=1, value=2020)
        total_bedrooms = bedrooms.number_input("Total bedrooms", min_value=0, value=307)
        population = residents.number_input("Population", min_value=1, value=855)

        homes, income, coast = st.columns(3, vertical_alignment="bottom")
        households = homes.number_input("Households", min_value=1, value=283)
        income_usd = income.number_input("Median household income (1990 USD)", min_value=0, value=50099)
        ocean = coast.selectbox("Ocean proximity", OCEAN_CATEGORIES)
        submitted = st.form_submit_button("Estimate median home value", type="primary", icon=":material/home:")

    features = {
        "longitude": longitude,
        "latitude": latitude,
        "housing_median_age": median_age,
        "total_rooms": total_rooms,
        "total_bedrooms": total_bedrooms,
        "population": population,
        "households": households,
        "median_income": income_usd / 10_000 if income_usd is not None else None,
        "ocean_proximity": ocean,
    }
    return submitted, features


def submit_estimate(service: PredictionService, model_revision: int, features: dict):
    st.session_state.pop("estimate", None)
    if any(value is None for value in features.values()):
        st.error("Fill in all nine block group fields, then submit again.")
        return
    if features["total_bedrooms"] > features["total_rooms"]:
        st.error("Total bedrooms cannot exceed total rooms. Check both counts and submit again.")
        return

    row = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    try:
        with st.spinner("Estimating median home value…"):
            value = float(service.predict(row)[0])
    except BlockingIOError:
        st.warning("All prediction slots are occupied. Please submit again in a moment.")
        return
    except Exception:
        LOGGER.exception("Block group prediction failed")
        st.error("The model could not produce an estimate. Check the server log for the cause.")
        return
    st.session_state.estimate = (model_revision, value, features)


def main():
    st.set_page_config(page_title="California home value estimator", page_icon=":material/home:", layout="wide")
    show_header()

    # Reserve the score area so the form can render while the first evaluation runs.
    performance = st.container()
    submitted, features = block_group_form()
    try:
        model_revision = MODEL_PATH.stat().st_mtime_ns
        service = load_service(model_revision)
    except Exception:
        LOGGER.exception("Could not load %s", MODEL_PATH)
        st.error("The saved model could not be loaded. Check artifacts/models/final_model.joblib and the project's Python environment.")
        show_geography(None)
        return
    with performance:
        show_performance(service, model_revision)

    if submitted:
        submit_estimate(service, model_revision, features)
    estimate = st.session_state.get("estimate")
    profile = None
    if estimate and estimate[0] == model_revision:
        _, value, profile = estimate
        with st.container(border=True):
            st.metric(
                "Estimated median home value (1990 USD)", f"${value:,.0f}",
                help="The census data records all values at or above its upper limit as $500,001.",
            )
            st.caption(
                f"Last submitted block group · {profile['latitude']:.2f}° N, "
                f"{abs(profile['longitude']):.2f}° W · {profile['ocean_proximity']}"
            )
            st.markdown("This estimate describes the area and cannot be interpreted as an appraisal of an individual home today.")
            if profile["ocean_proximity"] == "ISLAND":
                st.info("Expert review suggested. The training set contains only two island block groups.")
    show_geography(profile)


if __name__ == "__main__":
    main()
