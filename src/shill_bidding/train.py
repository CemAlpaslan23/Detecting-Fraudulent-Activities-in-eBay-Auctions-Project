"""Tune the models, choose one by cross-validation and evaluate on held-out auctions.

Run with: uv run python -m shill_bidding.train
"""

import json

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from shill_bidding.data import (
    AUCTION_ID,
    BIDDER_ID,
    FEATURES,
    ROOT,
    SEED,
    TARGET,
    load_data,
    split_by_auction,
)
from shill_bidding.evaluate import compute_metrics, plot_confusion_matrix, plot_precision_recall
from shill_bidding.features import build_pipeline

DOMINANT_FEATURE = "Successive_Outbidding"
REPORTS = ROOT / "reports"
MODEL_PATH = ROOT / "models" / "model.joblib"


def candidates() -> dict:
    """Return each model with a small grid that includes class weighting."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000),
            {
                "model__alpha": [0.0001, 0.001, 0.01, 0.1, 1],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=SEED),
            {
                "model__max_depth": [3, 5, 10, None],
                "model__min_samples_leaf": [1, 5, 20],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, random_state=SEED),
            {
                "model__max_depth": [5, 10, None],
                "model__min_samples_leaf": [1, 5],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "XGBoost": (
            XGBClassifier(random_state=SEED, n_jobs=1),
            {
                "model__n_estimators": [100, 300],
                "model__max_depth": [3, 5],
                "model__learning_rate": [0.05, 0.1],
                "model__scale_pos_weight": [1, 8],  # 8 is roughly normal / fraud
            },
        ),
    }


def grouped_cv() -> StratifiedGroupKFold:
    return StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)


def tune(train: pd.DataFrame, features: list[str]) -> dict[str, GridSearchCV]:
    searches = {}
    for name, (model, grid) in candidates().items():
        search = GridSearchCV(
            build_pipeline(model, features),
            grid,
            scoring="average_precision",
            cv=grouped_cv(),
            n_jobs=-1,
        )
        searches[name] = search.fit(train, train[TARGET], groups=train[AUCTION_ID])
        print(f"  {name}: CV average precision {search.best_score_:.4f}")
    return searches


def best_name(searches: dict[str, GridSearchCV]) -> str:
    """Pick the model by cross-validation score only, never by test score."""
    return max(searches, key=lambda name: searches[name].best_score_)


def report(search: GridSearchCV, test: pd.DataFrame) -> dict:
    return {
        "cv_average_precision": round(float(search.best_score_), 4),
        "cv_std": round(float(search.cv_results_["std_test_score"][search.best_index_]), 4),
        "best_params": {k.removeprefix("model__"): v for k, v in search.best_params_.items()},
        "test": compute_metrics(
            test[TARGET], search.predict(test), search.predict_proba(test)[:, 1]
        ),
    }


def baselines(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    dummy = build_pipeline(DummyClassifier(strategy="prior"), FEATURES).fit(train, train[TARGET])
    rule = (test[DOMINANT_FEATURE] > 0).astype(int)
    return {
        "Always normal": compute_metrics(
            test[TARGET], dummy.predict(test), dummy.predict_proba(test)[:, 1]
        ),
        f"{DOMINANT_FEATURE} > 0": compute_metrics(test[TARGET], rule, rule),
    }


def group_check(pipeline, train: pd.DataFrame) -> dict:
    """Compare CV scores when folds keep auctions together and when they keep bidders together."""
    result = {}
    for label, column in {"by_auction": AUCTION_ID, "by_bidder": BIDDER_ID}.items():
        scores = cross_validate(
            pipeline,
            train,
            train[TARGET],
            groups=train[column],
            cv=grouped_cv(),
            scoring=["f1", "average_precision"],
        )
        result[label] = {
            metric: round(float(scores[f"test_{metric}"].mean()), 4)
            for metric in ["f1", "average_precision"]
        }
    return result


def main() -> None:
    df = load_data()
    train, test = split_by_auction(df)
    reduced = [feature for feature in FEATURES if feature != DOMINANT_FEATURE]

    print("Tuning with all features")
    full_searches = tune(train, FEATURES)
    print(f"Tuning without {DOMINANT_FEATURE}")
    reduced_searches = tune(train, reduced)

    selected, selected_reduced = best_name(full_searches), best_name(reduced_searches)
    model = full_searches[selected].best_estimator_
    base = baselines(train, test)
    results = {
        "seed": SEED,
        "split": {
            "train_rows": len(train),
            "test_rows": len(test),
            "test_auctions": int(test[AUCTION_ID].nunique()),
            "test_fraud_rows": int(test[TARGET].sum()),
        },
        "baselines": base,
        "all_features": {
            "selected": selected,
            "models": {name: report(search, test) for name, search in full_searches.items()},
        },
        "without_successive_outbidding": {
            "selected": selected_reduced,
            "models": {name: report(search, test) for name, search in reduced_searches.items()},
        },
        "group_check": group_check(model, train),
    }

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    plot_precision_recall(
        test[TARGET],
        {
            f"{selected}, all features": model.predict_proba(test)[:, 1],
            f"{selected_reduced}, without {DOMINANT_FEATURE}": reduced_searches[
                selected_reduced
            ].predict_proba(test)[:, 1],
        },
        base[f"{DOMINANT_FEATURE} > 0"],
        REPORTS / "figures" / "precision_recall.png",
    )
    plot_confusion_matrix(
        test[TARGET],
        model.predict(test),
        f"{selected} on held-out auctions",
        REPORTS / "figures" / "confusion_matrix.png",
    )
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print(f"Selected: {selected}")
    print(json.dumps(results["all_features"]["models"][selected]["test"], indent=2))


if __name__ == "__main__":
    main()
