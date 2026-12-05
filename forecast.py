"""Forecast a monthly economic series (e.g. Ethiopia's year-on-year inflation) with SARIMA.

Input: CSV with a date column and a value column, one row per month.
    python forecast.py inflation.csv --date-col date --value-col inflation --horizon 12
"""
import argparse
import itertools
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")


def load(path, date_col, value_col):
    df = pd.read_csv(path, parse_dates=[date_col])
    s = df.set_index(date_col)[value_col].astype(float).sort_index()
    return s.asfreq("MS").interpolate()  # month-start frequency, fill small gaps


def search_order(y, seasonal=12):
    """Small grid search over SARIMA orders, picking the lowest AIC."""
    best = (np.inf, None, None)
    for p, d, q in itertools.product(range(3), range(2), range(3)):
        for P, D, Q in itertools.product(range(2), range(2), range(2)):
            try:
                fit = SARIMAX(y, order=(p, d, q), seasonal_order=(P, D, Q, seasonal),
                              enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
            except Exception:
                continue
            if fit.aic < best[0]:
                best = (fit.aic, (p, d, q), (P, D, Q, seasonal))
    return best[1], best[2]


def mape(actual, pred):
    actual, pred = np.asarray(actual), np.asarray(pred)
    return float(np.mean(np.abs((actual - pred) / actual)) * 100)


def backtest(y, order, seasonal_order, test_months=12):
    """One-step-ahead rolling forecast over the last test_months, compared with a naive baseline."""
    preds, naive = [], []
    for i in range(len(y) - test_months, len(y)):
        train = y.iloc[:i]
        fit = SARIMAX(train, order=order, seasonal_order=seasonal_order,
                      enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        preds.append(fit.forecast(1).iloc[0])
        naive.append(train.iloc[-1])
    actual = y.iloc[-test_months:]
    return mape(actual, preds), mape(actual, naive)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--date-col", default="date")
    p.add_argument("--value-col", default="inflation")
    p.add_argument("--horizon", type=int, default=12)
    args = p.parse_args()

    y = load(args.csv, args.date_col, args.value_col)
    print(f"{len(y)} monthly observations: {y.index.min():%Y-%m} to {y.index.max():%Y-%m}")

    order, seasonal_order = search_order(y)
    print(f"Best SARIMA{order}x{seasonal_order}")

    model_mape, naive_mape = backtest(y, order, seasonal_order)
    print(f"Backtest MAPE (last 12 months): SARIMA {model_mape:.2f}%  vs  naive {naive_mape:.2f}%")

    fit = SARIMAX(y, order=order, seasonal_order=seasonal_order,
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    fc = fit.get_forecast(args.horizon)
    mean, ci = fc.predicted_mean, fc.conf_int(alpha=0.2)  # 80% interval
    out = pd.DataFrame({"forecast": mean, "lower_80": ci.iloc[:, 0], "upper_80": ci.iloc[:, 1]})
    out.to_csv("forecast.csv")
    print(out.round(2))

    ax = y.plot(figsize=(10, 4), label="actual")
    mean.plot(ax=ax, label="forecast")
    ax.fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1], alpha=0.25, label="80% interval")
    ax.set_title("Monthly inflation forecast")
    ax.legend()
    plt.tight_layout()
    plt.savefig("forecast.png", dpi=150)
    print("Saved forecast.csv and forecast.png")


if __name__ == "__main__":
    main()
