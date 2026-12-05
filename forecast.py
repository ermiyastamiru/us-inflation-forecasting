"""Forecast monthly US inflation with SARIMA.

Input: CSV with a date column and a value column, one row per month.

    # already an inflation rate (%)
    python forecast.py inflation.csv --date-col date --value-col inflation --horizon 12

    # a price index such as CPI-U from FRED (CPIAUCSL): convert to year-over-year % first
    python forecast.py CPIAUCSL.csv --date-col observation_date --value-col CPIAUCSL --yoy
"""
import argparse
import itertools
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")


def load(path, date_col, value_col, yoy=False):
    df = pd.read_csv(path, parse_dates=[date_col])
    s = pd.to_numeric(df.set_index(date_col)[value_col], errors="coerce").sort_index()
    s = s.asfreq("MS").interpolate()  # month-start frequency, fill small gaps
    if yoy:
        s = (s.pct_change(12) * 100).dropna()  # index level -> year-over-year inflation %
    return s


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


def mae(actual, pred):
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(pred))))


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
    return mae(actual, preds), mae(actual, naive)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--date-col", default="date")
    p.add_argument("--value-col", default="inflation")
    p.add_argument("--yoy", action="store_true", help="input is a price index; convert to YoY %%")
    p.add_argument("--horizon", type=int, default=12)
    args = p.parse_args()

    y = load(args.csv, args.date_col, args.value_col, args.yoy)
    print(f"{len(y)} monthly observations: {y.index.min():%Y-%m} to {y.index.max():%Y-%m}")

    order, seasonal_order = search_order(y)
    print(f"Best SARIMA{order}x{seasonal_order}")

    model_mae, naive_mae = backtest(y, order, seasonal_order)
    print(f"Backtest MAE (last 12 months, pct points): SARIMA {model_mae:.3f}  vs  naive {naive_mae:.3f}")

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
    ax.set_title("US monthly inflation forecast (YoY %)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("forecast.png", dpi=150)
    print("Saved forecast.csv and forecast.png")


if __name__ == "__main__":
    main()
