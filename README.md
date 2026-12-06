# NIFTY 50 Stock Direction Prediction and Risk Management Research

Machine-learning pipeline on 65 NSE stocks (~470K daily rows): technical-indicator features, 3-day direction
prediction, backtesting with transaction costs, ATR-based stop-loss simulation, walk-forward validation, SHAP analysis.

[Open in Colab](https://colab.research.google.com/github/amrutaiti10-coder/nifty50-ml-trading-research/blob/main/nifty50_ml_trading_pipeline.ipynb)

## Results (test period)
| Model | Accuracy |
|---|---|
| LightGBM | 50.5% |
| CatBoost | 50.9% |
| XGBoost | 50.8% |
| Random Forest | 50.2% |
| LSTM | 51.0% |
| Dense neural network | 51.4% |

Accuracy stays close to 50%, which shows how difficult daily direction prediction is.

## Contents
Data cleaning, features, models, portfolio and top-5 backtests, ATR stop-loss simulation, KMeans regimes,
SHAP feature pruning, walk-forward testing.

## Data
Add the dataset name and link here (the archive.zip of NIFTY 50 stock CSVs).

## Limitations and next steps
Some cells split by row rather than by date, and the ATR simulation can count overlapping trades. Planned:
fix these, add Logistic Regression and SVM baselines, and compare ML versus rule-based strategies with and
without the stop-loss.
