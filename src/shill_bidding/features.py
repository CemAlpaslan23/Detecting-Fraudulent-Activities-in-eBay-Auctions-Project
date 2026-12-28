"""Preprocessing that is fitted together with the model."""

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler


def build_pipeline(model: BaseEstimator, features: list[str]) -> Pipeline:
    """Select and scale the given features, then fit the model.

    Scaling lives inside the pipeline so that cross-validation fits it on the
    training folds only. Columns that are not listed, such as IDs, are dropped.
    """
    preprocess = ColumnTransformer([("scale", MinMaxScaler(), features)], remainder="drop")
    return Pipeline([("preprocess", preprocess), ("model", model)])
