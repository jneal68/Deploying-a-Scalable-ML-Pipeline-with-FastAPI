"""Unit tests for the data processing and model functions."""
import os

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from ml.data import apply_label, process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    save_model,
    train_model,
)

CAT_FEATURES = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]


@pytest.fixture(scope="module")
def sample_df():
    """A tiny, hand-built frame shaped like census.csv."""
    return pd.DataFrame(
        {
            "age": [39, 50, 38, 53, 28, 37],
            "workclass": [
                "State-gov",
                "Self-emp-not-inc",
                "Private",
                "Private",
                "Private",
                "Private",
            ],
            "fnlgt": [77516, 83311, 215646, 234721, 338409, 284582],
            "education": [
                "Bachelors",
                "Bachelors",
                "HS-grad",
                "11th",
                "Bachelors",
                "Masters",
            ],
            "education-num": [13, 13, 9, 7, 13, 14],
            "marital-status": [
                "Never-married",
                "Married-civ-spouse",
                "Divorced",
                "Married-civ-spouse",
                "Married-civ-spouse",
                "Married-civ-spouse",
            ],
            "occupation": [
                "Adm-clerical",
                "Exec-managerial",
                "Handlers-cleaners",
                "Handlers-cleaners",
                "Prof-specialty",
                "Exec-managerial",
            ],
            "relationship": [
                "Not-in-family",
                "Husband",
                "Not-in-family",
                "Husband",
                "Wife",
                "Wife",
            ],
            "race": [
                "White",
                "White",
                "White",
                "Black",
                "Black",
                "White",
            ],
            "sex": ["Male", "Male", "Male", "Male", "Female", "Female"],
            "capital-gain": [2174, 0, 0, 0, 0, 0],
            "capital-loss": [0, 0, 0, 0, 0, 0],
            "hours-per-week": [40, 13, 40, 40, 40, 40],
            "native-country": [
                "United-States",
                "United-States",
                "United-States",
                "United-States",
                "Cuba",
                "United-States",
            ],
            "salary": ["<=50K", "<=50K", "<=50K", "<=50K", "<=50K", ">50K"],
        }
    )


@pytest.fixture(scope="module")
def processed(sample_df):
    X, y, encoder, lb = process_data(
        sample_df,
        categorical_features=CAT_FEATURES,
        label="salary",
        training=True,
    )
    return X, y, encoder, lb


def test_process_data_shapes_and_types(processed, sample_df):
    """process_data returns a 2-D numeric feature matrix and a 1-D binarized
    label vector of matching row count."""
    X, y, encoder, lb = processed
    assert isinstance(X, np.ndarray)
    assert isinstance(y, np.ndarray)
    assert X.shape[0] == len(sample_df)
    assert y.shape[0] == len(sample_df)
    assert set(np.unique(y)) <= {0, 1}
    assert X.dtype == np.float64


def test_process_data_inference_mode_matches_training(processed, sample_df):
    """Processing in inference mode with the fitted encoder and label
    binarizer gives the same feature width as training."""
    X_train, _, encoder, lb = processed
    X_infer, y_infer, _, _ = process_data(
        sample_df,
        categorical_features=CAT_FEATURES,
        label="salary",
        training=False,
        encoder=encoder,
        lb=lb,
    )
    assert X_infer.shape == X_train.shape
    assert np.array_equal(y_infer, processed[1])


def test_train_model_returns_fitted_random_forest(processed):
    """train_model fits a RandomForestClassifier that can predict on the
    training data."""
    X, y, _, _ = processed
    model = train_model(X, y)
    assert isinstance(model, RandomForestClassifier)
    preds = inference(model, X)
    assert len(preds) == len(y)
    assert set(np.unique(preds)) <= {0, 1}


def test_compute_model_metrics_known_values():
    """compute_model_metrics returns precision, recall and F1 for a known
    y/pred pair."""
    y = np.array([0, 0, 1, 1, 1, 0])
    preds = np.array([0, 1, 1, 1, 0, 0])
    precision, recall, fbeta = compute_model_metrics(y, preds)
    assert precision == pytest.approx(2 / 3)
    assert recall == pytest.approx(2 / 3)
    assert fbeta == pytest.approx(2 / 3)


def test_compute_model_metrics_perfect_prediction():
    """Identical labels and predictions score 1.0 on every metric."""
    y = np.array([0, 1, 1, 0])
    precision, recall, fbeta = compute_model_metrics(y, y)
    assert (precision, recall, fbeta) == (1.0, 1.0, 1.0)


def test_save_and_load_model_round_trip(processed, tmp_path):
    """A pickled model loads back and produces identical predictions."""
    X, y, _, _ = processed
    model = train_model(X, y)
    path = os.path.join(tmp_path, "model.pkl")
    save_model(model, path)
    loaded = load_model(path)
    assert np.array_equal(inference(model, X), inference(loaded, X))


def test_apply_label_maps_binary_to_string():
    """apply_label turns the binary prediction into the census salary label."""
    assert apply_label(np.array([1])) == ">50K"
    assert apply_label(np.array([0])) == "<=50K"
