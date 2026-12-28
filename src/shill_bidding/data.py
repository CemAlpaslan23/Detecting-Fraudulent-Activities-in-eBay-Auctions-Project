"""Load, validate and split the Shill Bidding Dataset."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "shill_bidding.csv"

SEED = 42
TARGET = "Class"
AUCTION_ID = "Auction_ID"
BIDDER_ID = "Bidder_ID"
ID_COLUMNS = ["Record_ID", AUCTION_ID, BIDDER_ID]
FEATURES = [
    "Bidder_Tendency",
    "Bidding_Ratio",
    "Successive_Outbidding",
    "Last_Bidding",
    "Auction_Bids",
    "Starting_Price_Average",
    "Early_Bidding",
    "Winning_Ratio",
    "Auction_Duration",
]


def validate(df: pd.DataFrame) -> None:
    """Raise ValueError if the data does not have the expected structure."""
    missing = set(ID_COLUMNS + FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.isna().any().any():
        raise ValueError("The dataset contains missing values")
    if not df[TARGET].isin([0, 1]).all():
        raise ValueError(f"{TARGET} must contain only 0 and 1")


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    validate(df)
    return df


def split_by_auction(df: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out about 20% of rows, keeping each auction on one side of the split.

    Bids from one auction share values such as its duration and starting price,
    so a random row split would put related rows in both sets.
    """
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, df[TARGET], groups=df[AUCTION_ID]))
    return df.iloc[train_idx], df.iloc[test_idx]
