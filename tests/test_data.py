import pytest

from shill_bidding.data import (
    AUCTION_ID,
    FEATURES,
    ID_COLUMNS,
    TARGET,
    load_data,
    split_by_auction,
    validate,
)


@pytest.fixture(scope="module")
def df():
    return load_data()


def test_split_keeps_auctions_apart(df):
    train, test = split_by_auction(df)
    assert set(train[AUCTION_ID]).isdisjoint(test[AUCTION_ID])
    assert len(train) + len(test) == len(df)


def test_split_preserves_size_and_fraud_rate(df):
    _, test = split_by_auction(df)
    assert len(test) / len(df) == pytest.approx(0.2, abs=0.03)
    assert test[TARGET].mean() == pytest.approx(df[TARGET].mean(), abs=0.02)


def test_features_exclude_ids_and_target():
    assert set(FEATURES).isdisjoint([*ID_COLUMNS, TARGET])


def test_validate_rejects_missing_column(df):
    with pytest.raises(ValueError, match="Missing columns"):
        validate(df.drop(columns="Bidding_Ratio"))


def test_validate_rejects_missing_values(df):
    broken = df.copy()
    broken.loc[0, "Bidding_Ratio"] = None
    with pytest.raises(ValueError, match="missing values"):
        validate(broken)


def test_validate_rejects_unknown_label(df):
    broken = df.copy()
    broken.loc[0, TARGET] = 2
    with pytest.raises(ValueError, match="only 0 and 1"):
        validate(broken)
