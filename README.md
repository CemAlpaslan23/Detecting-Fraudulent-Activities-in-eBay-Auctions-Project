# Detecting Shill Bidding in eBay Auctions

In shill bidding, a seller (or someone working with them) bids on the seller's own item to push the price up. This project trains a classifier that flags this behaviour using the way a bidder acts in an auction.

It started as a course project for CS210 (Introduction to Data Science). I later turned the original notebook into a small Python package and fixed several problems in how the models were evaluated.

## Results

I compared the models on 161 auctions (1,268 rows, 136 of them fraudulent) that were not used for training or tuning. Precision, recall and F1 are for the fraud class.

| Model | Precision | Recall | F1 | Average precision | False alarms | Missed fraud |
|---|---|---|---|---|---|---|
| Always normal | 0.000 | 0.000 | 0.000 | 0.107 | 0 | 136 |
| Rule: `Successive_Outbidding > 0` | 0.795 | 1.000 | 0.886 | 0.795 | 35 | 0 |
| Logistic Regression | 0.890 | 0.831 | 0.859 | 0.954 | 14 | 23 |
| Decision Tree | 0.964 | 0.978 | 0.971 | 0.980 | 5 | 3 |
| **Random Forest** | 0.971 | 0.971 | 0.971 | 0.996 | 4 | 4 |
| XGBoost | 0.957 | 0.978 | 0.967 | 0.994 | 6 | 3 |

Random Forest was selected because it had the best cross-validation score on the training data. The tree-based models are very close, and with 136 fraudulent rows in the test set, a difference of a few errors is not enough to call one better than another.

### One feature does most of the work

`Successive_Outbidding` measures whether a bidder outbids themselves while already winning. Flagging every row where it is above 0 catches all the fraud in the test set, with 35 false alarms. The Random Forest cuts those false alarms to 4, but misses 4 fraudulent rows.

Without this feature, the results are much weaker:

| Model | Precision | Recall | F1 | Average precision | False alarms | Missed fraud |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.727 | 0.529 | 0.613 | 0.745 | 27 | 64 |
| Decision Tree | 0.476 | 0.890 | 0.621 | 0.712 | 133 | 15 |
| Random Forest | 0.775 | 0.507 | 0.613 | 0.762 | 20 | 67 |
| **XGBoost** | 0.764 | 0.596 | 0.669 | 0.771 | 25 | 55 |

![Precision-recall curves](reports/figures/precision_recall.png)

![Confusion matrix](reports/figures/confusion_matrix.png)

All of these numbers come from [`reports/metrics.json`](reports/metrics.json), which the training command writes.

## Setup

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). This command installs the locked dependencies, trains the models and recreates the reports:

```bash
uv run python -m shill_bidding.train
```

The trained model is saved to `models/model.joblib`. To run the checks:

```bash
uv run pytest
uv run ruff check .
```

To open the notebook, install its extra packages with `uv sync --group notebook` and select the `.venv` environment in your editor.

## How it works

- **Split:** about 20% of the rows are held out. Each auction is either in the training set or in the test set, never both.
- **Preprocessing:** min-max scaling is part of the scikit-learn pipeline, so it only ever learns from training data.
- **Tuning:** each model gets a small grid search with 5-fold cross-validation, also grouped by auction. The grids include class weighting, because only 10.7% of the rows are fraudulent.
- **Metric:** models are selected by average precision, which summarises the precision-recall curve. Accuracy is misleading here: always predicting "normal" is about 89% accurate.

```
data/                 dataset
notebooks/eda.ipynb   data exploration
reports/              metrics and figures
src/shill_bidding/
  data.py             loading, validation and splitting
  features.py         preprocessing pipeline
  train.py            tuning, model selection and the main command
  evaluate.py         metrics and figures
tests/
```

### What changed from the course version

- The scaler was fitted on the full dataset before splitting. It is now fitted on training data only.
- Rows were split at random, so nearly every test auction also appeared in training.
- Only XGBoost was tuned, and models were compared on the test set. Now every model is tuned, and the choice uses cross-validation.
- The reported "99.946% accuracy" was actually a cross-validated ROC-AUC score.
- Three engineered features were dropped, because the original feature selection had not kept any of them.

## Limitations

- The dataset page does not explain how the labels were made. If `Successive_Outbidding` played a part in the labelling, the scores say more about the labelling than about real fraud.
- The data covers auctions of one product, so the results may not carry over to others.
- About 87% of the bidders in the test set also appear in the training set. Cross-validation grouped by bidder gave almost the same average precision (0.9973, against 0.9976 when grouped by auction).
- I explored the full dataset before settling on this setup, so the test set is not completely untouched.
- Some features, such as `Winning_Ratio`, may only be known after an auction ends. This makes the model better suited to reviewing past auctions than to stopping fraud as it happens.

## Data

[Shill Bidding Dataset](https://archive.ics.uci.edu/dataset/562/shill+bidding+dataset) (2020), UCI Machine Learning Repository. https://doi.org/10.24432/C5Z611

The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The copy in `data/` has been renamed; its contents are unchanged.

## License

The code is available under the [MIT License](LICENSE).
