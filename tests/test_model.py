import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from shill_bidding.data import FEATURES, ID_COLUMNS, TARGET, load_data, split_by_auction
from shill_bidding.evaluate import compute_metrics
from shill_bidding.features import build_pipeline
from shill_bidding.train import candidates


@pytest.fixture(scope="module")
def split():
    return split_by_auction(load_data())


def test_scaler_is_fitted_on_training_rows_only(split):
    train, _ = split
    # Drop the rows with the highest value so the full data has a different maximum.
    subset = train[train["Bidding_Ratio"] < train["Bidding_Ratio"].max()]
    pipeline = build_pipeline(LogisticRegression(max_iter=1000), FEATURES)
    pipeline.fit(subset, subset[TARGET])
    scaler = pipeline.named_steps["preprocess"].named_transformers_["scale"]
    np.testing.assert_allclose(scaler.data_max_, subset[FEATURES].max())


def test_predictions_ignore_ids_and_target(split):
    train, test = split
    pipeline = build_pipeline(LogisticRegression(max_iter=1000), FEATURES)
    pipeline.fit(train, train[TARGET])
    changed = test.copy()
    changed[[*ID_COLUMNS, TARGET]] = 0
    np.testing.assert_array_equal(pipeline.predict_proba(test), pipeline.predict_proba(changed))


@pytest.mark.parametrize("name", list(candidates()))
def test_training_is_reproducible(split, name):
    train, test = split
    scores = []
    for _ in range(2):
        model, _ = candidates()[name]
        pipeline = build_pipeline(model, FEATURES).fit(train, train[TARGET])
        scores.append(pipeline.predict_proba(test)[:, 1])
    np.testing.assert_array_equal(*scores)


def test_compute_metrics_on_known_example():
    metrics = compute_metrics([0, 0, 1, 1], [0, 1, 1, 0], [0.1, 0.8, 0.9, 0.2])
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
