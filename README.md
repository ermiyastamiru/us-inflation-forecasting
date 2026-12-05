# Ethiopia Inflation Forecasting 📈

Time-series forecasting of **monthly inflation** with seasonal ARIMA (SARIMA), built to be honest about accuracy.

## What it does
1. Loads a monthly series from CSV and regularizes it to month-start frequency
2. **Grid-searches SARIMA orders** and picks the lowest AIC
3. Runs a **rolling one-step backtest** over the last 12 months and compares MAPE with a **naive baseline** (last value) - a model is only useful if it beats naive
4. Forecasts the next N months with **80% prediction intervals**
5. Saves forecast.csv and a chart (forecast.png)

## Data
Use official monthly CPI / year-on-year inflation figures, e.g. from the Ethiopian Statistics Service, the National Bank of Ethiopia, or the IMF / World Bank data portals. Save them as a CSV:
```
date,inflation
2019-01-01,10.7
...
```
(the row above only shows the format)

## Run
```bash
pip install -r requirements.txt
python forecast.py inflation.csv --date-col date --value-col inflation --horizon 12
```

## Roadmap
- [ ] Add exogenous drivers (exchange rate, fuel prices) with SARIMAX
- [ ] Compare with Prophet and gradient-boosted lag models
- [ ] Food vs non-food inflation
